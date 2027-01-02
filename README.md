# YOLOv7 for multi-camera, small-object fine-tuning

This fork of [YOLOv7](https://github.com/WongKinYiu/yolov7) (base: upstream commit `a207844`) is for fine-tuning small
models (mainly `yolov7-tiny`) on several camera datasets at once, with small objects, many unbalanced classes, IR
footage, and each camera's native resolution. This README lists every change: what it is for, how to use it, and how
it is implemented. For the original YOLOv7 documentation (pretrained weights and benchmarks, export to ONNX /
TensorRT, pose estimation, instance segmentation) see the
[upstream README](https://github.com/WongKinYiu/yolov7/blob/main/README.md).

Unless stated otherwise, a feature is off by default: a stock data yaml (`train:` / `val:`) with no new flags trains as
upstream YOLOv7 does. This was checked: a seeded stock training run gives the same `results.txt`, value for value,
before and after the changes. The exceptions are listed in [Behaviour changes](#behaviour-changes-without-new-flags).

## Quick start

**Install**: Python 3.8+, then `pip install -r requirements.txt` (works with current PyTorch, NumPy 2 and Pillow 10+;
see [section 1](#1-compatibility-with-recent-libraries)).

**Stock data yaml, with the most useful new options:**

```shell
python train.py --weights yolov7-tiny.pt --cfg cfg/training/yolov7-tiny.yaml --data data/your.yaml \
  --hyp data/hyp.finetune.sgd.yaml --epochs 100 --batch-size 32 --img-size 640 640 --device 0 \
  --seed 42 --label-folder-name labels \
  --fitness-metric-weights 0 0 1 0 --area-int 64 256 1024 \
  --close-mosaic 10 --patience 30 --train-cache-path ./cache/exp1 --test-cache-path ./cache/exp1
```

`--label-folder-name labels` is needed for upstream-style datasets: this fork's default label folder is
`labels_upright`.

**Several cameras / datasets at once** (one target camera, the others as extra data):

1. Copy [`data/mixed/template.yaml`](data/mixed/template.yaml) and set paths, `nc`, `names` and weights
   ([section 8](#8-multi-source-weighted-training)).
2. Check what each dataset will contribute, without training:
   `python -m utils.mixed_data --data your.yaml --epochs 150 --img-size 1280 --close-mosaic 10 --measure 64`
3. Train with the same `train.py` command, `--data your.yaml`, `--img-size` = the deployment frame's long side.
4. Test: `python test.py --data your.yaml --weights runs/train/exp/weights/best.pt --img-size 1280` (target camera),
   `--source camA` (another camera), `--freq-groups` (rare / common / frequent classes), `--invert` (other IR polarity).
5. Deploy at the native frame size: `python detect.py --weights best.pt --img-size 1280 ...`

**Common recipes:**

| Need | Use | Section |
|---|---|---|
| Reproducible experiments | `--seed 42` | [2](#2-reproducible-training) |
| Metrics per object size | `--area-int 64 256 1024` | [6](#6-evaluation-and-fitness) |
| Select `best.pt` on mAP@.5 | `--fitness-metric-weights 0 0 1 0` | [6](#6-evaluation-and-fitness) |
| Select `best.pt` on several sensors' val sets (mean, geomean, min or pooled) | `val_policy:` in the data yaml | [8](#per-epoch-validation) |
| `best.pt` from the best stretch of epochs, not a lucky single one | `--fitness-smooth 5` or `val_policy: smooth: 5` | [6](#fitness-smoothing---fitness-smooth-n-or-smooth-n-under-val_policy) |
| Keep small objects at their pixel size | `resize: native` in the data yaml, `scale_min` / `scale_max` in the hyp | [9](#9-native-scale-loading-and-augmentation) |
| Weights for a generalist / fine-tuning mix | `tools/propose_weights.py --purpose ...` | [8](#proposing-weights-toolspropose_weightspy) |
| Rare classes | `tools/class_audit.py`, then `repeat_factor_threshold:` in the data yaml, `--freq-groups` to evaluate | [10](#10-repeat-factor-sampling), [14](#14-tools-scripts-and-example-configs) |
| A bigger model to guide tiny | `--teacher yolov7.pt` | [11](#11-knowledge-distillation) |
| IR white-hot and black-hot | `px_inversion_prob:` + `inversion_border:` in the data yaml, `test.py --invert` | [12](#12-ir-polarity-inversion-grayscale-and-jpeg-compression) |
| RGB data supplementing IR | `to_gray: 1.0` on the RGB source | [12](#12-ir-polarity-inversion-grayscale-and-jpeg-compression) |
| Compressed camera / video-link frames, clean training data | `jpeg_prob:` + `jpeg_quality:` on the clean sources | [12](#12-ir-polarity-inversion-grayscale-and-jpeg-compression) |
| Open-source / curated data to look like your sensor (blur, noise, JPEG measured on it) | `sensor_profile:` + `profile_source_params:` on those sources, `tools/calibrate_curated.py` | [13](#13-sensor-profile-augmentation) |
| Curated open-source vehicles (the data curation repo) | a `type: curated` source | [8](#curated-open-source-data-type-curated) |
| Faster loading of curated large images (4K, aerial, satellite tiles) | `tools/pretile_curated.py`, then `tile_cache:` on the source | [8](#curated-open-source-data-type-curated) |
| Start from a model with other classes | `--transfer-head`, `--class-map OLD=NEW` | [7](#7-training-recipe-options) |

## Contents

| # | Feature | Enable with | Main files |
|---|---|---|---|
| 1 | [Compatibility with recent PyTorch / NumPy / Pillow / Python](#1-compatibility-with-recent-libraries) | always on | `utils/torch_utils.py`, `utils/metrics.py`, `utils/plots.py`, `utils/loss.py`, `models/experimental.py`, `train.py` |
| 2 | [Reproducible training](#2-reproducible-training) | `--seed [N]`, `--deterministic`, `--deterministic-algorithms` | `utils/torch_utils.py`, `utils/general.py`, `utils/datasets.py`, `train.py` |
| 3 | [Configurable label folder](#3-configurable-label-folder) | `--label-folder-name` | `utils/datasets.py` |
| 4 | [Label caches: location, validity, clean-up](#4-label-caches) | `--train-cache-path`, `--test-cache-path`, `--keep-cache` | `utils/datasets.py`, `utils/mixed_data.py`, `train.py`, `test.py` |
| 5 | [AdamW and hyperparameter files](#5-adamw-and-hyperparameter-files) | `--adam`, `data/hyp.{scratch,finetune}.{sgd,adamw}.yaml` | `train.py`, `data/` |
| 6 | [Evaluation: per-area and per-frequency metrics, configurable fitness](#6-evaluation-and-fitness) | `--area-int`, `--freq-groups`, `--fitness-metric-weights`, `--fitness-area-weights` | `test.py`, `utils/metrics.py`, `train.py` |
| 7 | [Training recipe options](#7-training-recipe-options) | `--close-mosaic`, `--clip-grad`, `--patience`, `--unfreeze-epoch`, `--transfer-head`, `--dry-run` | `train.py`, `utils/train_settings.py`, `utils/run_plan.py`, `utils/datasets.py`, `utils/transfer.py` |
| 8 | [Multi-source (weighted) training](#8-multi-source-weighted-training), incl. [curated open-source data](#curated-open-source-data-type-curated) | `train_sources:` in the data yaml (`type: curated` sources) | `utils/mixed_data.py`, `utils/curated.py`, `train.py`, `test.py` |
| 9 | [Native-scale loading and augmentation](#9-native-scale-loading-and-augmentation) | `resize:` in the data yaml, `scale_min` / `scale_max` in the hyp | `utils/datasets.py`, `utils/autoanchor.py` |
| 10 | [Repeat-factor sampling for rare classes](#10-repeat-factor-sampling) | `repeat_factor_threshold:` in the data yaml | `utils/mixed_data.py`, `utils/datasets.py` |
| 11 | [Knowledge distillation](#11-knowledge-distillation) | `--teacher`, `--distill-weight` | `utils/distill.py`, `train.py`, `train_aux.py` |
| 12 | [IR polarity inversion, grayscale and JPEG compression](#12-ir-polarity-inversion-grayscale-and-jpeg-compression) | `px_inversion_prob:` + `inversion_border:`, `to_gray:`, `jpeg_prob:` + `jpeg_quality:` in the data yaml; `test.py --invert` | `utils/datasets.py`, `utils/mixed_data.py`, `test.py` |
| 13 | [Sensor-profile augmentation](#13-sensor-profile-augmentation) | `sensor_profile:` + `profile_source_params:` in the data yaml, `tools/calibrate_curated.py` | `utils/sensor_aug.py`, `utils/sensor_profile.py`, `utils/datasets.py`, `tools/calibrate_curated.py` |
| 14 | [Tools, scripts and example configs](#14-tools-scripts-and-example-configs) | | `tools/class_audit.py`, `tools/propose_weights.py`, `scripts/`, `data/mixed/` |

Also: [Behaviour changes without new flags](#behaviour-changes-without-new-flags), [What was tested](#what-was-tested),
[Known limitations](#known-limitations), [Citation](#citation).

`train.py` has every feature. `train_aux.py` (W6 / E6 / D6 / E6E models with auxiliary heads) has 1-6, 11, 12 and 13
(with a stock data yaml) and `--transfer-head`, not 4's automatic cache deletion, the rest of 7, 8, 9 or 10.

---

## Behaviour changes without new flags

| Change | Upstream | Now | Why |
|---|---|---|---|
| Default label folder | `labels` | `labels_upright` | project convention; `--label-folder-name labels` restores upstream |
| Label caches | kept next to the labels, never checked | deleted when the run ends; rebuilt if made for other images, another label folder, or label / image files of another size | stale caches silently fed old labels to new runs |
| Pooled `train:` lists | cache named after the first folder (overwriting that folder's own cache) | own cache file, `<name>_pooled_<hash>.cache` | a later single-folder run loaded every pooled image as that folder |
| Mosaics mixing polygon- and box-labelled images | labels matched to the wrong polygons; the rest zeroed and dropped | polygons used only when every label in the mosaic has one, else boxes | objects lost their boxes whenever a mosaic mixed the two label formats |
| OTA loss (`loss_ota: 1`, the default of every hyp file) | per image, (objects × candidates × classes) copies of the predictions with an autograd graph: memory grows with objects² × classes (out-of-memory errors, the reason many train with `loss_ota: 0`); one GPU sync per object; `cuda:0` hard-coded (failed on CPU, wrong device on DDP ranks > 0); x and w of targets scaled by the image height | the same matching (bit-identical losses in tests, ties broken alike) from (objects × candidates) tensors, without gradients, batched per `dynamic_k`; the targets' device; width for x / w. One OTA call, 2 × 300 objects: 3.3 GB → 0.12 GB with 80 classes, 189 → 109 MB with 3 | `loss_ota: 0` gave up YOLOv7's main training improvement to avoid crashes |
| No label files found | warning, then metrics of 0 | error naming the folder searched | a wrong label folder looked like a bad model |
| `--adam` | Adam | AdamW | decoupled weight decay |
| `test.test()` | returns 3 values | returns 4: `(results, maps, times, area_results)` | per-area metrics; update scripts that unpack it |
| `attempt_load` | failed on checkpoints whose weights require grad (`epoch_*.pt`) | works | fusion now runs under `torch.no_grad()` |
| Val / test labels of a class >= nc | counted as missed objects: recall and mAP silently lower (mAP averages over the label classes, so a 6-class val set for a 1-class model divides it by about 6) | error naming the val set, suggesting `--single-cls` | e.g. 1-class pretraining validated on 6-class sensor val sets |
| `jpeg_prob` (data yaml) | each frame as loaded, before the mosaic (this fork's earlier behaviour) | once on the final training sample; `jpeg_stage: image` restores the earlier behaviour | a mosaic loads 4-9 full frames: the per-frame JPEG made the CPU-bound dataloader about 50% slower per sample |
| `--multi-scale` | crashed on Python >= 3.12 | works | `random.randrange` needs ints |
| IoU helpers (`box_iou`, `wh_iou`, `box_giou`, `box_ciou`, `box_diou`), anchor areas | `.prod(2)` over broadcast (N, M, 2) tensors | `w * h` elementwise (`utils/general.py: wh_prod`), identical values | on GPUs newer than the PyTorch build's CUDA (e.g. B300, sm_103, with CUDA 12.8) these reductions are JIT-compiled by NVRTC, which rejects the architecture: validation crashed with `nvrtc: error: invalid value for --gpu-architecture` |

---

## 1. Compatibility with recent libraries

**Purpose.** Upstream YOLOv7 fails on current PyTorch (2.6+), NumPy (2.x), Pillow (10+) and Python (3.12+). These
fixes keep older versions working.

| Problem | Fix | Where |
|---|---|---|
| `torch.load` defaults to `weights_only=True` (PyTorch 2.6), refusing pickled models and label caches | `torch_load()` passes `weights_only=False` only where the argument exists; every `torch.load` call uses it | `utils/torch_utils.py`, callers in `train*.py`, `detect.py`, `hubconf.py`, `models/experimental.py`, `utils/general.py`, `utils/datasets.py`, `utils/aws/resume.py` |
| `np.trapz` removed (NumPy 2) | `np.trapezoid` with `np.trapz` fallback | `utils/metrics.py` |
| `np.int` removed (NumPy 1.24) | `int` | `utils/datasets.py`, `deploy/triton-inference-server/processing.py` |
| `ImageFont.getsize` removed (Pillow 10) | `getbbox` with `getsize` fallback | `utils/plots.py` |
| Aux / bin OTA losses mix CPU and GPU tensors (PyTorch 1.13+) | layer indices created on the targets' device | `utils/loss.py` |
| Fusing a checkpoint with `requires_grad` weights fails | fuse under `torch.no_grad()` | `models/experimental.py: attempt_load` |
| `random.randrange` rejects floats (Python 3.12) | integer bounds in `--multi-scale` | `train.py`, `train_aux.py` |

---

## 2. Reproducible training

**Purpose.** Re-running a configuration gives the same data, augmentations and (on CPU) the same results, so
differences between experiments come from the change being tested.

**Usage.**
- `--seed` (42) or `--seed N`: seeds everything and turns on `--deterministic`.
- `--deterministic` without `--seed`: keeps the upstream seeds (`2 + rank`) with deterministic cuDNN.
- `--deterministic-algorithms` (with `--seed`): also `torch.use_deterministic_algorithms`, for runs as reproducible as
  PyTorch allows on GPU (slower). Operations without a deterministic CUDA version (e.g. some upsampling backward
  passes) log a warning naming them (default, `warn`) or stop training (`strict`). Implies
  `--deterministic`; kept on `--resume`.

**Implementation.**
- `utils/torch_utils.py: init_torch_seeds / set_deterministic`: `torch.manual_seed`, `torch.cuda.manual_seed_all`;
  deterministic mode sets `cudnn.benchmark = False`, `cudnn.deterministic = True`.
  `set_deterministic_algorithms` (`--deterministic-algorithms`): `torch.use_deterministic_algorithms(True,
  warn_only=...)` and `CUBLAS_WORKSPACE_CONFIG=:4096:8` (required for deterministic cuBLAS), set before any CUDA work.
- `utils/general.py: init_seeds`: Python, NumPy and PyTorch seeds; `train.py` seeds each DDP rank with `seed + rank`.
- Stock data loader (`utils/datasets.py: create_dataloader`): seeded `torch.Generator`, `seed_worker` re-seeding NumPy
  and `random` in each worker, `DistributedSampler(seed=seed)`.
- Multi-source loader (section 8): every sample gets its own augmentation seed derived from (seed, source, position in
  the source's stream), so the data does not depend on the number of workers, resuming or loader rebuilds.
- `--evolve` mutations are seeded with `seed + generation`.

**Notes.** GPU runs are not guaranteed bit-identical: some CUDA operations (e.g. upsampling backward) accumulate in a
non-deterministic order; `--deterministic-algorithms` removes all others and names these. Checked on CPU only: two
seeded runs with `--deterministic-algorithms strict` give identical results. Resumed runs differ slightly from uninterrupted ones because checkpoints store fp16 weights;
the data stream itself resumes exactly.

---

## 3. Configurable label folder

**Purpose.** Label sets live in folders next to `images/` with different names (e.g. `labels_upright`,
`labels_version1`).

**Usage.** `--label-folder-name NAME` (default `labels_upright`): `/dir/images/x.jpg` reads `/dir/NAME/x.txt`. In a
multi-source yaml, `label_folder:` sets it per source or for all sources.

**Implementation.** `utils/datasets.py: img2label_paths(paths, label_folder_name)`, used by `LoadImagesAndLabels`,
W&B dataset logging and the tools. Caches record the folder they were built from and are rebuilt for another one.
A dataset without any label file raises `FileNotFoundError` naming an example path searched and how to fix it.

---

## 4. Label caches

**Purpose.** YOLOv7 caches parsed labels in `.cache` files. Upstream writes them next to the labels and reuses them
without checking, so edited or replaced labels could be silently ignored, and pooled folder lists overwrote another
folder's cache.

**Usage.** Pass `--train-cache-path` / `--test-cache-path` (`train.py`, `train_aux.py`; `test.py` takes
`--test-cache-path`) to keep every label cache of a run in one place. Training prints all cache files it uses
(`label caches: ...`). With a multi-source yaml there is one cache per source, named after the source:

| Flag value | Stock data yaml | `train_sources` data yaml |
|---|---|---|
| `cache/exp1.cache` (a `.cache` file) | exactly that file | `cache/exp1.<source>.train.cache` (`.val.cache` for `--test-cache-path`) |
| `cache/exp1` (a directory, created if needed) | `cache/exp1/labels_<hash>.cache` | `cache/exp1/<source>.train.cache` (`.val.cache`) |
| not given | next to the labels (upstream) | next to each source's labels |

Per-source `cache_path:` / `val_cache_path:` in a multi-source yaml override the flags.

**Caches are deleted when the run ends**, finished or stopped (error, Ctrl+C, SIGTERM / SIGHUP from a scheduler), so
every run reads the current label files; `--keep-cache` keeps them (also for `test.py`, and for the tools that build
the training datasets: `tools/propose_weights.py` when it measures objects, `python -m utils.mixed_data --measure`,
`tools/inspect_sample.py`). These tools also take `--train-cache-path`, so a kept cache is where `train.py` with the
same flag looks for it; `train.py` still deletes it at the end unless it also has `--keep-cache`.

Where caches go without a flag (upstream's rule): beside the label folder, named after it. Images in
`/data/camA/images/train` with labels in `/data/camA/labels/train` give `/data/camA/labels/train.cache`; a `.txt`
image list `/data/camA/train.txt` gives `/data/camA/train.cache`; a pooled list of folders adds `_pooled_<hash>`.
Curated sources (`type: curated`) write no label cache.

**Implementation (`utils/datasets.py`).**
- `LoadImagesAndLabels`: cache path resolution (file, or directory + `labels_<hash of image paths>.cache`); pooled
  lists get `_pooled_<hash>`; a cache is rebuilt if its image list or label folder differs from the current ones, if
  any label file's content changed (an md5 of every label file, so an edit that keeps the size, such as a class id
  1 -> 2 or two files swapped, is caught), or if any image's size or modification time changed. Upstream compared
  only the sum of all file sizes (and disabled even that). Reading the labels for this takes about 1 s per 100k files
  on a local disk; the scan it saves opens every image.
- Caches are written atomically (a temporary file, then renamed), so runs started together on the same labels
  (parallel seeds, several `propose_weights.py --measure`) never read a half-written cache.
- `delete_label_caches_at_exit()`: every cache read or written is recorded; an `atexit` handler deletes them (and
  directories left empty). SIGTERM / SIGHUP are turned into a normal exit. Only the main process cleans up (not
  dataloader workers, not other DDP ranks). Called by `train.py` and `test.py`.

**Notes.** A hard kill (SIGKILL, out-of-memory killer) cannot be caught: delete the caches listed at startup by hand.
The size check catches added, removed or emptied label files and most edits, but not an edit that keeps a file's
size exactly, which is why caches are also deleted after each run.

---

## 5. AdamW and hyperparameter files

**Purpose.** AdamW for fine-tuning, and ready-made hyperparameters for `yolov7-tiny`.

**Usage.** `--adam` now uses `torch.optim.AdamW`. Hyp files based on `hyp.scratch.tiny.yaml` (tiny's lighter
augmentation and loss gains):

| File | lr0 | lrf | weight_decay | warmup_epochs | warmup_bias_lr |
|---|---|---|---|---|---|
| `hyp.scratch.sgd.yaml` | 0.01 | 0.01 | 0.0005 | 3 | 0.1 |
| `hyp.finetune.sgd.yaml` | 0.001 | 0.1 | 0.0005 | 1 | 0.01 |
| `hyp.scratch.adamw.yaml` | 0.001 | 0.01 | 0.05 | 3 | 0 |
| `hyp.finetune.adamw.yaml` | 1e-5 | 0.1 | 0.05 | 1 | 0 |
| `hyp.scratch.p5.adamw.yaml` | 0.001 | 0.01 | 0.05 | 3 | 0 |

`hyp.scratch.p5.adamw.yaml` is for the full `yolov7` / `yolov7x` (`train.py`, `cfg/training/yolov7.yaml`, from
`yolov7_training.pt`): `hyp.scratch.p5.yaml`'s loss gains (`cls` 0.3, `obj` 0.7) and augmentation (`scale` 0.9,
`translate` 0.2, `mixup` and `paste_in` 0.15) with the AdamW settings above.

`train.py` warns if the hyp file name says AdamW but `--adam` is missing, or the reverse. The files contain
commented-out `scale_min` / `scale_max` ([section 9](#scale-augmentation-scale_min--scale_max)) and the optional
losses (`nwd`, `iou_loss`, `slide`; [section 7](#7-training-recipe-options)).

### Warmup and weight-decay scaling (optional hyp keys)

Without these keys training is exactly as before (the shipped hyp files do not set them). Given at the values in the
"default" column they also change nothing.

| Key | Default | Meaning |
|---|---|---|
| `warmup_min_iters` | 1000 | floor on the warmup length in loader iterations (batches). Upstream's fixed floor: warmup is `max(round(warmup_epochs x batches per epoch), 1000)`, so on small epochs it spans many more than `warmup_epochs` (40 batches an epoch: 25 epochs instead of 3). 0: exactly `warmup_epochs`. `warmup_epochs: 0` with `warmup_min_iters: 0`: no warmup |
| `warmup_max_fraction` | none | cap on the warmup length as a fraction of the run's iterations (epochs x batches per epoch), e.g. 0.1 |
| `weight_decay_scaling` | `effective_batch` | `effective_batch` (upstream): the decayed group (conv / linear weights) gets `weight_decay x global batch x accumulation / weight_decay_reference_batch`. Below a global batch of 64 accumulation brings it back to about `weight_decay`; at 128 (accumulation 1) `weight_decay: 0.05` becomes 0.10. `fixed`: `weight_decay` as given, at any batch. Biases and BatchNorm weights are never decayed |
| `weight_decay_reference_batch` | 64 | the batch `effective_batch` scales against (upstream's nominal batch). It does not change the accumulation, which stays at 64 / global batch |

The log shows the weight decay used (`Scaled weight_decay = 0.1 (weight_decay 0.05 x batch 128 x accumulate 1 / 64)`)
and the warmup used, in iterations and epochs, and what changed it (`warmup: 1000 iterations = 25.00 epochs
of 40 batches (requested 3 epochs = 120; raised to the warmup_min_iters floor)`). With gradient accumulation, optimizer
updates are fewer than iterations. During warmup the learning rate rises linearly from 0 (biases: from
`warmup_bias_lr`) to the scheduled value; after it, the cosine (or `--linear-lr`) schedule, stepped once per epoch.
Check whether the floor binds before changing it: it does when an epoch has fewer than `1000 / warmup_epochs` batches
(`data_plan.txt` and the log give the epoch size). Change one of warmup, weight decay and learning rate at a time.

---

## 6. Evaluation and fitness

### Per-area metrics: `--area-int`

**Purpose.** Precision, recall and mAP per object size, e.g. to see how small objects do.

**Usage.** `--area-int 300 650 1250` (in `train.py`, `train_aux.py`, `test.py`) reports `<300`, `300<=A<650`,
`650<=A<1250`, `>=1250`: box area in px² of the original image, each bin `lo <= area < hi`. Logged every epoch to
TensorBoard (`metrics_area/...`) and `area_results.txt`.

**Implementation.** `test.py` records each target's area and, per prediction, the area of the target it matched (or
its own area if unmatched). `utils/metrics.py: ap_per_area` assigns COCO-style: targets by their area, matched
predictions by their target's area, unmatched predictions by their own area, then runs `ap_per_class` per bin.
Checked against pycocotools COCOeval with the same area ranges (within 0.006 AP; the repo's AP interpolation reads
slightly higher than COCO's in general).

### Per class-frequency group: `--freq-groups`

**Purpose.** With many unbalanced classes, mAP averaged over all classes hides how rare classes do.

**Usage.** Training prints it automatically when there is more than one class; `test.py --freq-groups` computes it
from the training label files of the data yaml. Groups by the number of training frames containing the class (as
LVIS): rare 1-10, common 11-100, frequent >100, plus classes absent from training. Reported per group: classes, classes
with validation labels, labels, recall, mAP@.5, mAP@.5:.95.

**Implementation.** `utils/metrics.py: class_frames, ap_per_group`; `utils/mixed_data.py: train_class_frames`.

### Fitness: `--fitness-metric-weights`, `--fitness-area-weights`

**Purpose.** `best.pt`, `--patience` and `--evolve` select on "fitness", upstream fixed at
`0.1 x mAP@.5 + 0.9 x mAP@.5:.95`. For small objects, where the aim is finding them rather than tight boxes, mAP@.5
is usually the better criterion.

**Usage.**
- `--fitness-metric-weights P R mAP@.5 mAP@.5:.95`, e.g. `0 0 1 0`. Also used by `--evolve`.
- `--fitness-area-weights w1 ... wN` (one per `--area-int` bin): fitness = weighted mean of the bins' fitness; bins
  without labels are left out and the remaining weights renormalised. Not with `--evolve`.

**Implementation.** `utils/metrics.py: fitness(x, w), area_fitness`; `utils/general.py: print_mutation` takes the
weights.

### Fitness smoothing: `--fitness-smooth N` (or `smooth: N` under `val_policy:`)

**Purpose.** `best.pt` is normally the epoch with the highest fitness. Each epoch's val score is a noisy measurement,
so over many epochs the maximum tends to land on a lucky spike (e.g. one source's mAP jumping for one epoch) rather
than the best model. With smoothing, `best.pt` comes from the **best window of N consecutive validated epochs**
(highest mean fitness), and within it the epoch with the highest fitness of its own: a single lucky epoch cannot win
on its own, only one inside a good stretch.

**Usage.** `--fitness-smooth 5` (0: off, the default), or `smooth: 5` under `val_policy:` (setting both to different
values is an error). 5 suits runs of about 50 epochs; 3 for short ones. Too large a window blurs a real narrow peak.

**What changes.**
- `best.pt` is decided when a window ends: the window 35-39 is known at epoch 39, and its best epoch (say 37) is copied
  to `best.pt` then, so up to N-1 epochs late. The last N epochs' checkpoints are kept in `weights/recent/` for this
  (about 50 MB each for yolov7-tiny), removed at the end of the run; a stopped run keeps them for `--resume`, which
  also continues the window history (stored in the checkpoint).
- Only full windows count: no window of the first 1-4 epochs. With fewer validated epochs than N in all (e.g.
  `--notest`), `best.pt` is the best single epoch, as without smoothing (logged).
- Windows never span the `--close-mosaic` switch: the close-mosaic epochs are judged on their own, not averaged with
  the epochs before them. A close-mosaic segment shorter than N counts as one shorter (noisier) window at the end, with
  a warning; keep `--close-mosaic` at least N.
- `--patience` counts epochs since the best window's mean last improved. `best_fitness` in the checkpoint is that
  window mean. Before the first full window nothing has improved yet, so `--patience` shorter than N can stop a
  steadily improving run before any window, and so before any `best.pt` (the final model is then `last.pt`).
  `--patience-after-window` starts counting at the first window instead (opt-in: without it, upstream's counting). Best-fitness values of runs with and without smoothing (or with another N) are not comparable.
- With `val_policy:` the window averages the combined fitness (the epoch's mean / geomean / min / pooled value).
- Logged each epoch once a window is full (`fitness window: ...`) and in `fitness_smooth.txt` (epoch, window, its mean,
  the current `best.pt` epoch and its own fitness); the run ends with `best.pt = epoch E (fitness F), from epochs
  a-b (mean M)`. M is the less optimistic estimate of that stretch: F is the highest of N noisy values.
- Off with `--evolve` and `--nosave` (warning). `train_aux.py` does not support it.

**What it does not fix.** Every epoch is scored on the same val images, so whatever is unrepresentative about them is
shared by all epochs and survives the averaging: a small val set is as reliable as before. Consecutive epochs (EMA
weights) are correlated, so N epochs average out less noise than N independent measurements. To compare runs or
seeds, use the test set (`final_test.txt`), not the best fitness.

**Implementation.** `utils/metrics.py: FitnessSmoother`; `train.py` keeps the checkpoints and copies the picked one.

### Other `test.py` options

- `--source NAME`: with a multi-source yaml, test that source's val set instead of the target's (section 8).
- `--resize fit|native|<factor>`: override the data yaml's `resize` for this test (section 9).
- `--invert`: test the other IR polarity (section 12).

---

## 7. Training recipe options

All off by default; in `train.py`.

| Option | Purpose | Implementation |
|---|---|---|
| `--close-mosaic N` | Last N epochs on clean images (no mosaic, mixup or paste-in), as in later YOLO versions | `LoadImagesAndLabels.close_mosaic()` / `MixedDataset.close_mosaic()`, then `utils/datasets.py: rebuild_loader` restarts the workers (they hold their own copy of the dataset) |
| `--clip-grad X` | Clip the gradient norm, against loss spikes | `scaler.unscale_` then `clip_grad_norm_` before the optimizer step |
| `--val-batch-size N`, `--val-workers N` | Validation (and final test) batch size and dataloader workers per val loader | defaults: twice `--batch-size` (upstream) and `--workers`. GPU memory during validation scales with the batch size: with `resize: native`, val frames are full size (e.g. 1024-1280 px) where training uses crops, so val at twice the batch can need several times training's GPU memory; lower it (e.g. 32) when validation nears the GPU's memory. Val speed hardly depends on it. Fewer val workers cut host memory (each holds its own prefetched batches) |
| `--patience N` | Stop after N validated epochs without fitness improvement (the run then ends normally: final test, stripped weights) | best epoch tracked with `best_fitness`; DDP ranks stop together (broadcast); no effect with `--notest` |
| `--fresh-start` | Fine-tune from a mid-run checkpoint (`epoch_NNN.pt`, `weights/recent/`, the `last.pt` of a stopped run) as from a finished one. Without it, `--weights` with such an unstripped checkpoint restores its optimizer state, best fitness, EMA and epoch count and continues from the next epoch (upstream; now with a warning naming what was restored). With it, only the checkpoint's EMA weights are loaded (what was validated, and what a stripped `best.pt` holds) and the optimizer, EMA, epoch count and best fitness start fresh: training is then identical to starting from the same checkpoint stripped (tested). A finished, stripped `best.pt` already starts fresh. Not with `--resume` (refused). Restored optimizer groups keep the checkpoint's settings where they differ from this run's hyp, and the warning lists them per group: warmup rises to the checkpoint's `initial_lr` (with no warmup left, the first epoch uses its last learning rate); from the end of the epoch in which warmup ends, the schedule runs on the hyp's `lr0`; the checkpoint's weight decay and betas stay for the whole run. The same warning appears on `--resume` if the hyp file was edited. With `--transfer-head`, the head and class names come from the same source as the other weights (the EMA under `--fresh-start`) | `train.py`: checkpoint loading |
| `--val-start` | Before training (not again on `--resume`: the fitness measured then is kept in the checkpoint, so the end-of-run comparison is written once, after a resume too), validate the starting weights (`--weights`, or the random init) on the same val sets and fitness as every epoch (with `val_policy:`, per source and combined). Written to `val_start.txt`, which at the end of the run also gets the selected `best.pt`'s epoch and fitness against it (with smoothing: that epoch's own fitness, not the window mean), and says so when there is no improvement. Shows whether fine-tuning beat its starting point. Reporting only: never in `results.txt`, smoothing, `--patience` or `best.pt`; a copy of the model is evaluated and all random states are restored, so training is identical to a run without it (verified tensor for tensor). Not on `--resume`. Costs one validation | `train.py: start_evaluation` |
| `--save-period N` | Also save `weights/epoch_NNN.pt` every N epochs (upstream: `--save_period`, W&B upload only). Upstream already saves epoch 0, every 25th epoch and the last 5 | the checkpoint block in `train.py` / `train_aux.py` |
| (always on) checkpoint before validation | `last.pt` is written when an epoch's training ends, before it is validated, then again with the validation result. A run killed during validation (out of memory: the OOM killer ends the process without any error handling) keeps that epoch's weights. `--resume` continues from it; resumed after the final epoch, there is nothing left to train and the run finishes (test `last.pt` with `test.py`). That epoch's validation is then lost: plain `--resume` continues with the next epoch, so the epoch's fitness never counts for `best.pt` or the smoothing windows (after the final epoch, the last window never competes). `--resume --recover-validation` validates it first, once, without training it again, then continues. `best.pt` and the window's candidate checkpoints are saved before `last.pt` is replaced, so a kill between them also leaves the validation pending; recovery first removes that epoch's rows from `source_results.txt` and `fitness_smooth.txt` (only that epoch's; `results.txt` is rewritten from the checkpoint on any resume), so each is written once. TensorBoard may show the replayed epoch's points twice. Result: fitness history, windows and `best.pt` as in an uninterrupted run (tested with scores where the lost result decides the best window; the multi-source sampler then draws the next epoch as the uninterrupted run did). Checkpoints saved before this option existed do not record whether their validation finished and resume as usual (logged). The patience counter still restarts on resume. `--resume` on a run that already finished (its `last.pt` stripped) logs that and exits with code 0, so a backup job queued against a walltime limit (`sbatch --dependency=afterany:<job id>`, running `train.py --resume <run>/weights/last.pt`) is harmless | `train.py` / `train_aux.py`: `make_ckpt()` saved before `test.test`; the extra save costs well under a second for yolov7-tiny |
| `nwd: r` (hyp) | Tiny objects: box loss `(1 - r)(1 - CIoU) + r(1 - NWD)`, the Normalized Wasserstein Distance ([Wang et al. 2021](https://arxiv.org/abs/2110.13389)). IoU collapses when a tiny box is a pixel or two off (6 px box, 2 px shift: IoU 0.50, NWD 0.86) and is 0 without overlap; NWD decays smoothly. `nwd_c` (default 12.8): its constant in pixels, about the typical object size. Objectness targets stay CIoU. Try `r` 0.5 | `utils/loss.py: box_loss()`, `utils/general.py: bbox_nwd()` (all loss classes) |
| `nwd_assign: r` (hyp) | Tiny objects: SimOTA assignment (`ComputeLossOTA` and its variants) uses `(1 - r) IoU + r NWD` instead of IoU, both for each object's number of positives (sum of its top-k similarities) and its `-log` matching cost. A small object's IoU with every candidate is near 0 early on, so it gets one positive picked almost at random; with NWD it gets several, ranked by distance. In the NWD paper most of the gain on tiny objects (+6.2 of +6.7 AP on AI-TOD) came from assignment. Uses `nwd_c`. Candidates still come from the 3-cell prior and the `anchor_t` shape filter: a 5 px object on stock yolov7-tiny has about 5, so combine with the P2 config (about 20). Measured at initialisation, 5 px object on P2: 1 positive (IoU) vs 4 (`r` 0.5) | `utils/loss.py: assign_similarity()`, `utils/general.py: box_nwd()` |
| `iou_loss: wiou` (hyp) | Box loss Wise-IoU v3 ([Tong et al. 2023](https://arxiv.org/abs/2301.10051)) instead of CIoU: `1 - IoU` scaled up with centre distance, times a non-monotonic focusing weight of its "outlier degree" (`1 - IoU` / its running mean): most weight for ordinary boxes, less for very good ones and for outliers such as loose or wrong labels. Optional `wiou_alpha` (1.9), `wiou_delta` (3), `wiou_halflife` (7000 batches, running mean; updated in training only, restarts at resume). Blends with `nwd` like CIoU | `utils/loss.py: wiou_v3()`, `box_loss()` |
| `slide: 1` (hyp) | Slide loss on objectness ([Yu et al. 2022](https://arxiv.org/abs/2208.02019)): weight `e^(1 - mu)` for positives just below `mu` (the mean IoU of the level's positives), `e^(1 - IoU)` above, 1 for negatives: emphasises the hard cases near the positive / negative boundary, for recall | `utils/loss.py: SlideLoss` |
| `--unfreeze-epoch N` | Train with `--freeze` layers frozen, then unfreeze them from epoch N | re-enables `requires_grad` (frozen weights are already in the optimizer); not in DDP mode |
| (always on) missing dataset paths | Upstream checked only `val` and raised `Exception: Dataset not found.` without the path. Now every dataset path the yaml names is checked (stock yaml: `train` / `val` / `test`; `train_sources`: each source's `path` / `val` / `test`, curated `root` / `tile_cache`) and the error lists each missing one with its source and key (a missing `test:` path is only a warning: the final test reports it), e.g. `FileNotFoundError: Dataset not found: source camA: val: /data/camA/images/val`, plus the current folder when a path is relative. A stock yaml's `download:` still runs when `val` is missing | `utils/general.py: check_dataset` |
| (always on) label cache validity | Upstream reused a label cache unless the sum of all label and image file sizes changed, so a same-size edit (class id 1 -> 2, swapped files) kept the stale labels. Now labels are fingerprinted by content and images by size and modification time; any change rebuilds the cache, whatever its location (no need for a unique `--train-cache-path` per run). Caches from before are rebuilt once (cache version 0.3) | `utils/datasets.py: get_hash` |
| (always on) duplicate label lines | Upstream dropped an image, with all its labels, from training and val (`WARNING: Ignoring corrupted image and/or label ...: duplicate labels`) when its label file repeated a line. Now only the repeated lines are removed and the image is kept: one warning per file when the cache is built, and a total on every run that reads it. Label caches from before are rebuilt once (cache version 0.2). Other checks (coordinates out of [0, 1], negative values, unreadable images) still drop the image | `utils/datasets.py: cache_labels` |
| (always on) curves of the final model | Upstream drew the PR / F1 / P / R curves and confusion matrix from the last epoch's model, at the final scheduled epoch only (none after a `--patience` stop, none with `val_policy:`). Now they are drawn when the run ends, from the final model (`best.pt`, else `last.pt`, after it is stripped and after the final test), so they describe the weights you use and **their presence means the run's weights are final**; files are moved into place with `PR_curve.png` last. Without `val_policy:`, in the run folder on the fitness val set; with it, `plots/<source>/` per fitness source and the run folder's over those sources' detections together. One extra val pass per fitness val set. A failure is logged and never fails the run. The PR / F1 / P / R curves need at least one true positive (an untrained model gets only the confusion matrix); `run_info.yaml` (`status: finished` / `early-stopped`) is the marker that does not depend on that | `train.py: best_curves` |
| (always on) run bookkeeping | Each run folder gets `data.yaml` (a copy of the `--data` yaml as used, headed by its original path; on `--resume` a changed yaml is saved as `data.resumed_<time>.yaml` with a warning: the resumed training reads the data and hyp files by their paths, as they are now; likewise an edited hyp file is named key by key in a warning, `hyp.yaml` keeps the run's original and the new one is saved as `hyp.resumed_<time>.yaml`), `epoch_times.txt` (per epoch: minutes training, validating and saving, the epoch total, cumulative hours) and `run_info.yaml` (one entry per session, the first run and each `--resume`: host, GPU, data yaml path, start / end, epochs, hours, mean minutes per epoch training and per validation, batch sizes and workers; status `finished`, `early-stopped`, or `running` with no end if the run was killed or crashed). Next to upstream's `hyp.yaml` / `opt.yaml` | `utils/run_log.py`; `train.py` only |
| `--transfer-head` (`--class-map OLD=NEW ...`) | Start from `--weights` trained with other classes without losing the head. Stock loading keeps the head only when `nc` matches (and then by class index, whatever the names); otherwise the whole head starts fresh. This copies, at every level and anchor, the box and objectness outputs (class-agnostic: "where is an object" carries over) and the class outputs of classes with the same name, plus the `--class-map` pairs (names or indices, e.g. `--class-map vehicle=car` from a 1-class model, or `--class-map car=vehicle` from COCO). More classes: more pairs; one old class may start several new ones (`vehicle=car vehicle=truck`, subclasses of a pretrained parent); many: a yaml file, `--class-map map.yaml` with `{old: new}` or `{old: [new, ...]}` ([`data/class_map_example.yaml`](data/class_map_example.yaml)). Unmapped classes start fresh (prior bias). Example: [`scripts/train_transfer_head.sh`](scripts/train_transfer_head.sh). Without the flag, a warning names checkpoint classes that differ from the data yaml's | `utils/transfer.py`: the output convolutions (`m`, and `m2` of `IAuxDetect`) and `ImplicitM` scales are copied channel by channel, `ImplicitA` and (unless `--cfg` / hyp anchors are given) the anchors whole; the detection layer type, levels, anchors per level and input channels must match (error otherwise). The log line lists what was copied. `train.py` and `train_aux.py`; ignored on `--resume` |


### Dry run: `--dry-run`

Builds everything as for training (data and label caches, the sampler and its draws, the model, the optimizer and
scheduler, a checkpoint's restore, the validation sets), writes a plan and exits before the training loop: no
weights, results, TensorBoard or W&B. The plan goes to `runs/plans/<name>` (or `--project` / `--name`), never
`runs/train`. Same command as the run, plus `--dry-run`:

```bash
python train.py --dry-run --adam --weights '' --cfg cfg/training/yolov7-tiny.yaml --data generalist.yaml \
    --hyp data/hyp.scratch.adamw.yaml --epochs 100 --batch-size 128 --img-size 640 --fitness-metric-weights 0 0 0.9 0.1
```

| File | Contents |
|---|---|
| `summary.txt` | readable summary (also logged) |
| `effective_hyp.yaml` | settings as constructed: optimizer and per-group `initial_lr`, scheduler base rate and weight decay; batch, accumulation, images per update; weight decay (configured, scaling, effective); warmup (requested, floor, cap, effective, what decided it); schedule (type, `lr0`, nominal final `lr0 x lrf`); loss gains (configured and as scaled); the checkpoint and any optimizer settings it overrides; the validation setup. Derived values: never pass it to `--hyp` (the input is `hyp.yaml`) |
| `plan.json` | the same, the inputs (command, revision, seed, files, label caches), the forecast and the warnings |
| `lr_schedule.png` | each group's learning rate at every iteration; warmup shaded, the requested warmup end marked |
| `data_plan.txt` (multi-source) | the data plan training logs (below) |
| `hyp.yaml`, `opt.yaml`, `data.yaml` | the inputs, as a training run saves them |

*Inspected* values are read from the objects training would use. The *forecast* (the learning rate at every
iteration and update, each epoch's last-batch learning rate as TensorBoard's `x/lr0-2` will show it, the samples
per source) runs the training loop's and the sampler's own code: `utils/train_settings.py` holds the weight decay,
warmup, schedule, per-batch warmup step and loss gains, and training calls the same functions. It is not observed:
the first batch has not run.

Warnings: a source with a weight that gets no sample, a source drawn far from its requested share, frames never
loaded (the data plan's); a run spent entirely in warmup, or warmup over 20% of the run (a heuristic); optimizer
settings a mid-run checkpoint overrides.

Not with `--resume` (a resumed run is described by its `opt.yaml` and checkpoint), `--evolve` or under
`torch.distributed` (run it as one process: the plan is the same apart from the sampler padding each epoch to a
multiple of the GPUs). Label caches are deleted at the end as after training, unless `--keep-cache`.
---

## 8. Multi-source (weighted) training

**Purpose.** Fine-tune for a target camera with little data while also training on other cameras / datasets, to
bolster the target and avoid forgetting what the other data teaches, without letting the largest dataset dominate.

Train on several datasets ("sources") at once, with one **target** source (the deployment camera) and per-source
weights. Enabled by a `train_sources:` list in the data yaml; a plain `train:` / `val:` data yaml keeps the stock
YOLOv7 pipeline unchanged. Commented template: [`data/mixed/template.yaml`](data/mixed/template.yaml).

### Terms

Used here and in the logs:

- **sample**: one training input, an `--img-size` x `--img-size` crop (usually a mosaic). Every sample has the same
  pixels and compute, and is built entirely from one source.
- **training share** of a source: its share of the samples, i.e. of the training pixels and compute. **This is what
  the weights set**, exactly.
- **frame**: one image of a source. A sample is built from several frames: the sampled frame plus its mosaic, mixup and
  paste-in partners from the same source (**frames loaded**; some may be only partly in view). Smaller frames fill a
  mosaic with more of them, so a source's share of the frames can differ a lot from its training share.
- **objects**: labelled boxes in the samples, i.e. the supervision. A source's share of the objects also depends on how
  many objects its frames contain.

### Data yaml

```yaml
sampling: weighted        # weighted (default) | proportional (every image once per epoch, weights ignored)
resize: native            # default for all sources: fit | native | <scale factor>
fg_crop_prob: 0.5         # default for all sources
label_folder: labels      # default for all sources (otherwise --label-folder-name)
train_sources:
  - {name: camC, path: /data/camC/images/train, val: /data/camC/images/val, target: true, weight: 50}
  - {name: camA, path: /data/camA/images/train, val: /data/camA/images/val, weight: 30}
  - {name: camB, path: /data/camB/images/train, weight: 20, resize: 0.5}
weight_schedule:          # optional
  mode: step              # step | linear
  points:
    - {progress: 0.6, weights: {camC: 60, camA: 25, camB: 15}}   # or epoch: <n>
epoch_size: target        # default: --epochs = passes over the target | total | <source name> | <int>
nc: 1
names: ['object']
```

Per-source keys (most can also be set at the top level as the default for every source):

| Key | Default | Meaning |
|---|---|---|
| `name` | `source<i>` | used in logs, `weight_schedule`, `epoch_size`, `test.py --source` |
| `path` | required | training images: a dir or list file, or a list of them, pooled into one source as stock YOLOv7 pools `train: [a, b]` |
| `weight` | required for `weighted` | relative training share (normalised, any scale): 60 / 40 = 60% / 40% of the samples. 0: never sampled, but its `val` is still validated every epoch (e.g. your cameras, reported while pretraining on other data) |
| `target` | `false` | exactly one source: its `val` drives fitness / `best.pt` / `--patience` (unless a top-level `val_policy:` picks the fitness sources, [below](#per-epoch-validation)); autoanchor uses it |
| `val` | none | target: required (or a top-level `val:`), unless `val_policy:` is set. Other sources: opt-in validation, reported only (or fitness, if listed in `val_policy:`). A list is pooled too |
| `test` | none | final test set: after training, `best.pt` (else `last.pt`) is tested once on it and the result written to `final_test.txt` in the run folder ([below](#final-test-test)). A path (or list), or for a curated source a spec like its `val` |
| `resize` | top-level `resize`, else `fit` | `fit`: long side resized to `--img-size` (stock YOLOv7). `native`: never resized, objects keep their pixel size, `--img-size` is the training crop size. Number: fixed scale factor, for sources whose objects are at a different pixel scale (section 9) |
| `fg_crop_prob` | top-level, else 0.5 | `native` / factor only: chance a mosaic tile or crop is placed around an object (else at random) |
| `mosaic_max_cells` | top-level, else 6 | `native` / factor only: max mosaic cells per axis for frames smaller than the tiles (section 9). Lower it if data loading is the bottleneck |
| `repeat_factor_threshold` | top-level, else 0 (off) | repeat-factor sampling: frames with classes in fewer than this fraction of the source's frames are sampled more often (section 10) |
| `px_inversion_prob` | top-level, else 0 (off) | IR polarity: chance a training frame is inverted (255 - value: white-hot <-> black-hot) inside its `inversion_border` (section 12) |
| `inversion_border` | top-level, else none | `{top: .., bottom: .., left: .., right: ..}`: border width in pixels of the original frame that inversion leaves alone (an IR camera's black border; all 0 if there is none). Required when `px_inversion_prob` > 0 |
| `to_gray` | top-level, else 0 (off) | chance a training frame is converted to gray (3 equal channels), e.g. `1.0` for RGB frames supplementing IR. `1.0` also converts the source's val frames (section 12) |
| `jpeg_prob` | top-level, else 0 (off) | chance a training frame is JPEG re-encoded, at a random quality in `jpeg_quality`, e.g. clean synthetic or open-source frames when the cameras compress theirs (section 12). Validation is never compressed |
| `jpeg_quality` | top-level, else `[30, 95]` | `[low, high]`: the quality (1 worst - 100 best) is drawn uniformly from this range per frame; one number for a fixed quality |
| `jpeg_stage` | top-level, else `sample` | `sample`: JPEG once on the final training sample; `image`: on each loaded frame before the mosaic (earlier behaviour, several times the CPU) (section 12) |
| `sensor_profile` | none (off); per source only | a sensor's training profile (JSON from the annotation software), or a list of `{profile, weight, source_params}`: the sensor's measured blur, noise and JPEG on the final training samples, adding only what the source lacks (section 13). Not with `jpeg_prob` |
| `profile_prob`, `profile_source_params`, `profile_steps`, `profile_jitter` | top-level, else 0.8, required, `[blur, noise, jpeg]`, `[0.75, 1.25]` | chance a sample gets the profile; the folder of calibrations from `tools/calibrate_curated.py`; the steps (also `tone`, `stripes`); the random strength factor range (section 13) |
| `label_folder` | top-level, else `--label-folder-name` | label folder next to `images` |
| `cache_images` | target: `--cache-images`, others: off | cache this source's images in RAM |
| `simulated` | `false` | marks a simulated (synthetic) source for `tools/propose_weights.py` (fixed share, never the target); training ignores it |
| `share`, `share_final` | none | simulated sources: this source's own fixed share (and the share a fade ends at) for `tools/propose_weights.py`, instead of a part of `--sim-share`; training ignores them |
| `type` | none | `curated`: a curated open-source selection read in place ([below](#curated-open-source-data-type-curated)): `root:` and selection keys instead of `path:` |
| `cache_path`, `val_cache_path` | from `--train-cache-path` / `--test-cache-path`, else next to the labels | this source's label cache file or directory (overrides the flags, section 4) |

### Several datasets in one source

A source is a group of frames that share the source keys (weight, resize, inversion, ...): list several folders
under one name and they are concatenated into one pooled dataset, exactly as stock YOLOv7 does with `train: [a, b]`.
This is also how to have "several targets": put them in the one target source.

```yaml
  - name: ir
    path: [/data/ir_site1/images/train, /data/ir_site2/images/train]
    val: [/data/ir_site1/images/val, /data/ir_site2/images/val]
    target: true
```

Within a source frames are sampled uniformly, so the larger folder dominates. If the folders need their own share,
give them their own source (with its own `weight`) instead.

### Curated open-source data (`type: curated`)

Open-source datasets prepared by the data curation repo (its `curated_dataset/` folder: images in their original
formats, `_index/samples.parquet`, `<dataset>/annotation_<split>.parquet`, `manifest.json`) are read in place: no
conversion to YOLO label files, and its dataset selection (the curated variants) is applied as the curation repo
defines it. A curated source is an ordinary source otherwise: weight, `resize`, mosaic, val, every tool.

```yaml
  - name: open_vehicles
    type: curated
    root: /mnt/datasets/curated_dataset
    variant: bal50                   # dedup | bal50 | bal25 | bal50_hard | ... | bal / rand / rand_dedup + budget: N
    modality: rgb                    # rgb (EO models) | ir (IR models): required, never mixed
    # datasets: [...] / exclude_datasets: [...] / domains: [uav, aerial, satellite, synthetic]   (default: all)
    vehicle_class: 0                 # the class curated vehicles become (default 0)
    # tile_cache: /raid/curated_tiles  # optional: pre-tiled large images (tools/pretile_curated.py), faster loading
    weight: 10
    simulated: true                  # a fixed share in propose_weights (share: for its own share)
    val: {split: val, eval_variant: dedup_noleak, max_samples: 5000}   # optional
```

- **Unit.** A curated sample (a row of `_index/samples.parquet`): a whole image, or a 1024 px tile of an image whose
  long side is above 2048 px. Each sample is one frame here: its window is cropped out of the image when loaded (and
  shrunk to the image's `valid_region`, as the curation repo's loader does).
- **Selection.** Train: the variant's filter on the curation index (the variants are train-only). `variant:` uses a
  copy of the curation repo's list (`utils/curated.py: VARIANTS`); `curation_repo: /path/to/repo` uses the repo's own
  `curation.subsets.query_for()` instead (for variants added later), and `query:` takes any pandas query on the
  index. `datasets:` keeps only those datasets, `exclude_datasets:` drops some, `domains:` keeps the datasets of
  those domains (from `manifest.json`).
- **Labels.** Objects of super class `vehicle` (car, van, truck, bus, motorcycle, ... every vehicle type) become class
  `vehicle_class`; persons, cycles (riders included) and others are background. An object belongs to a window if at
  least 50% of its box is inside (`min_in_window`; its centre for zero-area boxes), as in the curation repo, and is
  clipped to it. **Samples overlapping an `ignore` region are skipped** (this loader has no ignore masking).
- **Val** (optional, reported only unless the source is the target): `split` (`val` or `test`), `eval_variant`
  (`raw`, `dedup`, `dedup_noleak`: without near-duplicates of train; default) or `query`, and `max_samples` (a fixed,
  seeded subset; `seed`) to keep per-epoch validation short. `val: true` takes the defaults.
- **Fingerprint.** Every selection is logged with its size and a fingerprint (`<samples>:<hash of the sample ids>`).
  `tools/propose_weights.py --out` writes them into the yaml (`fingerprint:` on the source and its val); training then
  stops if the selection is no longer the one the weights were proposed for (the curation was re-run, or the selection
  keys changed). Remove `fingerprint:` to accept a new selection.
- **Cost.** No label cache: the selection and the window labels are computed from the parquet files when the dataset
  is built (vectorised; scales with the annotations of the selected images). Needs `pandas` and `pyarrow`.
- **Pre-tiling (`tile_cache:`, faster loading).** A tile of a large image costs a decode of the whole image (a
  3840 x 2160 JPEG: about 65 ms per 1024 px tile, each time it is sampled). `tools/pretile_curated.py` stores each tile
  once as its own image, decoding every image once for all its tiles. The default tile format is JPEG quality 100 with
  full-resolution colour (4:4:4): about 9 ms per megapixel to decode, about 0.8 MB per megapixel, within a few grey
  levels of the original (typically 1). `--format webp` writes lossless WebP instead (the exact pixels, about twice as
  slow to decode, about the same size). The curated dataset is never modified, and calibration
  (`tools/calibrate_curated.py`) always reads the original images, never tiles:

  ```shell
  python tools/pretile_curated.py --data data/mixed/curated_pretrain.yaml --out /raid/curated_tiles --dry-run  # count, GB
  python tools/pretile_curated.py --data data/mixed/curated_pretrain.yaml --out /raid/curated_tiles
  ```

  Then set `tile_cache: /raid/curated_tiles` on the source. Labels are unchanged (still from the parquet files, per
  window); only the pixels come from the tile. Tiles are named by dataset, image path and window, so one folder serves
  every variant and budget: pre-tile the largest selection you train on (e.g. `dedup`, `--splits train val test`) and
  `bal50` reuses it, and a changed window (another `valid_region` setting) is a miss, read from the original image,
  never a wrong tile. Which windows are pre-tiled, so that a tile is only written where it reads faster than the original:
  every window of a slow-to-decode image (PNG, compressed TIFF, WebP; and 16-bit, palette or CMYK images in any format,
  which training converts after decoding), the whole image too; windows of a JPEG (or JPEG-compressed TIFF) whose image
  is at least `--min-ratio` times their area (default 1.25 with JPEG tiles, 2 with WebP); windows of an uncompressed
  image (TIFF, BMP, PPM: about 2 ms per megapixel, faster than any tile) whose image is at least 4 times their area.
  Whole-image and near-whole-image samples of a JPEG or an uncompressed image are read from the original. Grayscale
  images (IR, 16-bit) get one-channel JPEG tiles, read back as three equal channels. Start-up logs how many items come from the cache. Resumable (existing tiles are skipped); one process per
  core. A folder holding both formats reads `.jpg` first; to switch format, pre-tile into a new `--out` folder and
  point `tile_cache:` at it.
- **Equal budgets for variant comparisons** (dedup vs bal50, as the curation repo recommends: equal iterations, not
  equal epochs): an integer `epoch_size` (e.g. 100000) times `--epochs` is the same number of samples whatever the
  variant's size. [`data/mixed/curated_pretrain.yaml`](data/mixed/curated_pretrain.yaml) is a pretraining example with
  your cameras as weight-0 sources, validated every epoch.

Works in `train.py`, `test.py` (`--source <name>`: its val), the dry run, `tools/propose_weights.py` (frame counts =
selected samples), `tools/class_audit.py` and `tools/inspect_sample.py` (the image file and window of a sample: give
part of its id, `<dataset>/<relative image path>#<tile id>`, as `--image`).

### How it works

- **Sampling.** Epoch *e* has exactly `round(w_k(e) * epoch_size)` samples from source *k*, each built around one
  sampled frame. Each source is an endless stream of shuffled passes over its frames, so every frame is sampled once
  before any repeats. The mix is logged at the start and whenever it changes.
- **Samples stay within a source.** Mosaic, mixup and paste-in partners come from the source of the sampled frame, so
  a weight of 50% means 50% of the samples (training pixels and compute) come entirely from that source. It does
  **not** mean 50% of the frames or objects: those also depend on frame size (fill mosaic, section 9) and object
  density. The data plan and the per-epoch data log show all three shares.
- **Validation and fitness** use the target's val set, or the sources a top-level `val_policy:` lists; other
  sources' val sets are optional and only reported. Autoanchor uses the target.
- **Reproducibility.** With `--seed`, the data of every epoch (order and augmentations) depends only on the seed,
  config and epoch: not on `--workers`, resume or loader rebuilds (`--close-mosaic`). A source's stream is the same
  whatever the other sources' weights are, so two weightings are compared on the same random draws. (Resumed runs
  still differ slightly from uninterrupted ones because YOLOv7 checkpoints store fp16 weights.)

Not supported with `train_sources`: `--image-weights`, `--rect` (train), `train_aux.py`.

### Proposing weights: `tools/propose_weights.py`

Weights for a purpose, computed from the sources' frame counts (no training; the data yaml needs `train_sources` with
`name` and `path`, weights and `target` are not needed):

```bash
python tools/propose_weights.py --data data.yaml --purpose generalist --img-size 640 --hyp data/hyp.scratch.tiny.yaml
python tools/propose_weights.py --data data.yaml --purpose generalist --balance-by samples --epochs 100
python tools/propose_weights.py --data data.yaml --purpose generalist --max-repeat 300 --epochs 100
python tools/propose_weights.py --data data.yaml --purpose finetune --target camC --epochs 40 --out camC_ft.yaml
python tools/propose_weights.py --data data.yaml --purpose specialist --target camB --balance-by samples --frames camA=12285 camB=40048
python tools/propose_weights.py --data data.yaml --purpose generalist --simulated sim --sim-final 0.08 --max-repeat 300
```

| `--purpose` | For | Shares | `epoch_size` |
|---|---|---|---|
| `generalist` | one model for every source | ~ frames ^ `--power` (0.5, the square root: large sources lead, small ones are boosted without being repeated excessively); `--max-repeat N` caps any source at N samples per frame over the whole run, the rest of its share going to the others | `total` |
| `balanced` | every source trained as much | equal (small sources repeated most) | `total` |
| `finetune` (`--target` required) | fine-tuning from a model that already knows the domain (e.g. a generalist) | fixed: the target gets 90% (20k+ frames), 80% (5k+) or 70% (smaller), or `--target-share`; the others split the rest ~ frames ^ `--power` | `target` |
| `specialist` (`--target` required) | training for one source from a generic start (`yolov7-tiny.pt`) | the generalist mix first, then a linear `weight_schedule` to the finetune mix at 60% of `--epochs` | `target` |

**Simulated sources** (`simulated: true` on the source, or `--simulated name ...`) get a fixed share instead of one
sized by their frame count, which would let a large simulated set lead the mix: `--sim-share`, by default 15% for
`generalist` / `balanced` / `specialist` (its generalist mix) and 4% for `finetune`, split among the simulated sources
~ frames ^ `--power`. The real sources share the rest by the purpose's rule, and `--max-repeat` caps real sources only.
- `--sim-final S` fades simulation linearly to S (of the `--balance-by` quantity) by 60% of `--epochs` (front-loaded
  `weight_schedule`); the freed share goes to the real sources not capped by `--max-repeat`. `specialist` fades to 4% by default.
- A generalist's `epoch_size` is then the real frame count (an integer), so an epoch is a pass's worth of real data
  whatever the simulated count.
- The target must be a real source (without `--target`, the smallest real source is marked). Simulated sources need
  no val set; check that their objects have the real cameras' pixel size (`resize`, section 9).
- **Own shares**: `share: S` on a simulated source fixes its share at S (of the `--balance-by` quantity), e.g. a
  curated open-source source at 10% next to a simulator at `--sim-share`; the other simulated sources split
  `--sim-share`, the real sources the rest. `share_final: S2` fades that source linearly to S2 (as `--sim-final` does
  for the others; `--sim-final` leaves sources with their own share alone). Their sum must leave room for the real
  sources.
- Curated sources (`type: curated`) count their selected samples, and `--out` writes their selection fingerprints.

**Shares of what (`--balance-by`).** The weights set each source's share of the training samples (compute). A sample of
a source with small frames holds more frames (mosaic), and object density differs between sources, so the shares of the
frames loaded and of the objects can differ a lot from it (the data plan shows all three).
- `frames` (default): the purpose's shares are shares of the frames loaded, i.e. of the distinct content each source
  contributes. The tool converts them to sample weights with each source's frames per sample (from its frame size,
  `--img-size`, `--hyp`, as in the data plan: pass the ones you train with). Sources with large frames (fewer per
  sample) get more weight.
- `samples`: the shares are sample shares (compute), whatever the frame sizes.
- `objects`: shares of the objects, i.e. of the supervision. Objects per sample are measured on `--measure` built
  samples per source (256 by default; reads labels, slower). The label caches this builds are deleted on exit;
  `--keep-cache` keeps them for the training run (with `--train-cache-path` as you will pass to `train.py`).
  Full compensation can give a source with few objects per sample most of the samples (with equal shares, 20 vs 2
  objects per sample: 91% of the samples to the sparse source), and so most of the exposure to its backgrounds and
  sensor. `--object-compensation-power B` (0 to 1) divides by objects per sample to the power B instead: 1 (the
  default, and the same weights as without the flag) is full compensation, 0 is `--balance-by samples`, 0.5 half way
  in log terms (in the example, 76% of the samples and 24% of the objects to the sparse source). The plan's columns
  show each source's shares of the samples, frames and objects; compare powers 1, 0.5 and 0 per camera, at the same
  training budget, before choosing one.
  How precise is the measurement? `--measure-report FILE` adds, after the proposal (which stays the same), per source
  and phase (mosaic on, after `--close-mosaic`): objects per sample (mean, sd), the relative standard error of the mean
  (sd / sqrt(n) / mean: up to 10% stable, 10-20% consider more samples, above 20% check with a larger `--measure`;
  undefined with no objects), the weight uncertainty it implies (about B x the mosaic phase's relative error: weights
  go as 1 / objects per sample ^ B), the unique primary frames and their repeat rate, and the measurement hyp's
  mosaic / mixup / paste-in / scale (the proposal's `--hyp`: objects per sample depend on it). The readings are
  heuristics: samples share frames and mosaic partners, which the error estimate ignores, so it can be off either way (in a synthetic 3-source trial it overstated the spread of the weights across seeds at 256 and 512 samples).
  `--measure-seed S` (default 0, as before) draws other samples; a larger `--measure` extends the same ones (its
  first 64 are those of `--measure 64`). To decide a budget, compare the weights across seeds at each size, with the
  compensation power fixed:

  ```bash
  for n in 64 256 512; do for s in 0 1 2; do
    python tools/propose_weights.py --data datasets.yaml --purpose generalist --balance-by objects --hyp hyp.proposal.yaml \
        --img-size 640 --epochs 100 --measure $n --measure-seed $s --out w_${n}_${s}.yaml --measure-report r_${n}_${s}.yaml
  done; done
  ```

  If the weights at one size move across seeds about as much as `weight +/-` says, the report can be trusted and that
  size is enough where the spread is acceptable; if they move much more, frames shared between samples are the cause
  and a larger `--measure` is the fix.

Weights are percentages to 0.1, summing to 100 (rounding never lifts a capped source above its cap). It prints each
source's weight and its shares of the samples, frames loaded (and objects, with `--measure`) over the
run, samples and loads per frame (warning above `--warn-repeat`, 300 by default: a rule of thumb for full
augmentation, about 100 with light and 50 with no augmentation), and the yaml to merge; `--out` writes the whole data
yaml (comments are not kept). `--frames name=N ...` skips reading the folders (with `--balance-by samples` only). For `generalist` /
`balanced` without `--target`, the smallest source is marked target (its val picks `best.pt`). These are starting
points: check each source's val in `source_results.txt` and adjust.

### Epoch size

With weighted sampling there is no natural "one pass over the data", so `epoch_size` sets the epoch length (fixed
for the run, as the training loop needs constant batches per epoch):

- **`target` (default): `--epochs` = passes over the target**, exactly as when training on the target alone, whatever
  the weights and schedule: each target frame is sampled `--epochs` times. (With mosaic on, it is also loaded as a
  partner in other target samples, as in stock YOLOv7; the plan's `loads/frame` counts both.) The weights only decide
  how much other data is added, i.e. how long training takes. (The epoch is the target size divided by its weight
  averaged over the run, so with a schedule raising the target weight, early epochs hold fewer target samples and
  late epochs more.)
- `total`: as many samples per epoch as frames in all sources, the same iterations per epoch as
  `2_default_pooled.yaml`, so the same `--epochs` is the same training budget (used in the ladder)
- a source name: like `target`, anchored on that source instead
- an int

Everything YOLOv7 counts in epochs scales with the epoch length: the LR schedule, `warmup_epochs` (at least 1000
iterations), validation frequency, `--close-mosaic`, `--patience` and checkpoint saving. Schedule points given as
`progress` scale with `--epochs`; points given as `epoch` do not. Check a config with the dry run below: it shows
the training samples and per-source views of the whole run.

### Data plan and data log

Before training starts, the log (and `data_plan.txt`) shows what each source will contribute over the whole run:

| Column | Meaning | Accuracy |
|---|---|---|
| `frames` | frames in the source | exact |
| `training share`, `samples` | samples from the source: training pixels and compute; set by the weights | exact (the draws are fixed in advance) |
| `frames/sample` | frames loaded per sample with mosaic on: the sampled frame + mosaic / mixup / paste-in partners (1 in `--close-mosaic` epochs) | expected value from the mosaic geometry at the source's frame size and the hyp probabilities; matches measurements within ~0.5 |
| `frames loaded`, `share`, `loads/frame` | frames loaded over the run, their share, loads per frame of the source | from `frames/sample` |
| `never loaded` | share of the source's frames never loaded | estimate (partners are drawn at random) |
| `objects/sample`, `objects`, `share` | labelled objects in the samples: the supervision | measured on 64 samples per source built before training (with mosaic on, and separately for `--close-mosaic` epochs) |

A `NOTE` names every source whose frame or object share differs from its training share by 1.5x or more, or whose
frames are each sampled 50 times or more over the run (a heuristic). A `WARNING` (also logged as a warning) names
every source with frames that are never loaded; a source with a positive weight that gets no sample at all (each
epoch's draws are whole samples, split by largest remainder: at 400 draws an epoch, a 0.1% weight rounds to 0 every
epoch); and a source drawn more than 1.25x away from its requested share (a heuristic). Training is not changed: raise
the weight or `epoch_size` if the source should be trained on.

Check a config without training (`--hyp`, `--img-size` and `--close-mosaic` as for training; frame sizes are read
from the images; `--measure 64` also builds samples to count objects, which reads all labels; `--world-size N` for
an N-GPU run, which pads each epoch to a multiple of N):

```
python -m utils.mixed_data --data your.yaml --epochs 3 --img-size 1280 --close-mosaic 1 --measure 64
```
```
3 epochs x 40 samples/epoch = 120 training samples (each one --img-size crop: equal pixels and compute)
  source           frames  training share   samples  frames/sample  frames loaded   share  loads/frame  never loaded  objects/sample    objects   share
  camC                 24           60.0%        72            9.9            498   32.8%         20.8          0.0%             6.2        348   40.5%
  cam640              150           40.0%        48           31.4           1021   67.2%          6.8          0.1%            15.0        512   59.5%
  objects/sample: measured on samples built with mosaic on (and separately for the --close-mosaic epochs, included in objects)
  NOTE: frame / object shares differ from the training shares by 1.5x or more. Smaller frames fill a mosaic with more frames, and object density differs between sources: lower a source's weight if it should count less (the weights set training shares)
  NOTE: camC: 60% of the training, 33% of the frames loaded, 40% of the objects
  NOTE: cam640: 40% of the training, 67% of the frames loaded, 60% of the objects
```

Here the target (1280x720 frames) gets 60% of the training but only a third of the frames and 40% of the objects: at
`--img-size 1280` the 640x480 source fills each mosaic with three times as many frames. Lower its weight if it should
count less.

Every epoch, training also logs what it used (and appends it to `data_usage.txt`):

- `samples`, `training share`, `objects`, `share`, `objects/sample`: counted by the training loop on the batches it
  consumed: exact
- `frames/sample`, `frames loaded`, `share`: frames per sample counted by the data loader workers, times the samples
- `objects shrunk < 2 px`: share of objects augmentation shrank below 2 px, which YOLOv7 drops (counted by the
  workers)

In DDP the log covers the rank 0 process only (each GPU gets an equal share of the same mix).

### Validation and testing

#### Final test (`test:`)

A source with `test:` is tested **once, after the last epoch**, on the final model (`best.pt`, or `last.pt` without
validation), and `final_test.txt` in the run folder gets one row per source (images, labels, P, R, mAP@.5,
mAP@.5:.95) plus what was tested (for curated sources the selection summary and fingerprint). It is reporting only:
never fitness, `results.txt`, `best.pt` or `--patience`. Each source is tested on its own and a failure (missing
folder, unreadable image, out of memory) is logged and written to `final_test.txt` as `FAILED`, never raised, so a
finished run is not lost. Not run with `--evolve`.

```yaml
  - name: open
    type: curated
    ...
    val: {split: val, eval_variant: dedup_noleak, max_samples: 5000}   # every epoch, capped
    test: {eval_variant: dedup_noleak}                                 # once at the end, the whole test split
  - name: camA
    path: /data/camA/images/train
    val: /data/camA/images/val
    test: /data/camA/images/test
```

A curated `test:` takes the same keys as its `val:` (`split` defaults to `test`; `eval_variant`, `query`,
`max_samples`, `seed`, `fingerprint`); `test: true` takes the defaults. The same set without training:
`python test.py --data your.yaml --weights best.pt --source open --task test`.

#### Per-epoch validation

`best.pt` and all fitness options (`--fitness-metric-weights`, `--area-int`, `--fitness-area-weights`) use the target
source's val set. Non-target sources with a `val` are validated every epoch at their own scale and logged to
`source_results.txt` and TensorBoard (`metrics_source/<name>/...`), to watch for forgetting.

**`val_policy:` (fitness from several sources' val sets).** For a generalist (one model for several sensors),
fitness from one pooled val set is led by the largest val set. A top-level `val_policy:` instead takes each listed
source's val set on its own and combines their fitness:

```yaml
val_policy:
  sources: [camA, camB]       # each needs its own val:; other sources with a val: are reported only
  combine: mean               # mean (default) | geomean | min | pooled
  weights: {camA: 0.5, camB: 0.5}   # mean / geomean only; default equal; or `weights: count` (by val images)
  smooth: 5                   # optional: best.pt from the best window of 5 epochs (section 6, fitness smoothing)
```

| `combine` | Fitness | When |
|---|---|---|
| `mean` | weighted mean of each source's fitness | every sensor counts as much as its weight, whatever its val set's size |
| `geomean` | weighted geometric mean | also rewards balance: a point lost on a weak sensor costs more than one gained on a strong one (a source at 0 makes it ~0) |
| `min` | the worst source's fitness | worst-case selection; noisy with small val sets (each epoch's minimum jumps between sources) |
| `pooled` | one fitness over all the sources' detections together | as one val set made of all of them (the largest leads), and confidences are compared across sensors: what matters if one threshold is shared by all |

- Each source's fitness is computed as without a policy, from its own metrics and per-area results
  (`--fitness-metric-weights`, `--fitness-area-weights`), then combined. `best.pt`, `--patience` use the combined value.
- `results.txt` (P, R, mAP and val losses): the weighted mean over the sources (`min`: the plain mean), or the pooled
  values; with `geomean` / `min` it is therefore not the fitness itself. `source_results.txt` gets a `fitness` column:
  each policy source's own fitness, `-` for reported-only sources, and a `[<combine>]` row with the combined values and
  the fitness that `best.pt` uses. The log names the worst source each epoch. TensorBoard:
  `metrics_source/<name>/fitness`.
- The target then needs no val of its own (it still drives the training mix, `epoch_size` and autoanchor); it counts
  for fitness only if listed. Without `val_policy:` nothing changes. With `val_policy:`, the curves of the final
  model are drawn per source in `plots/<source>/`, and the run folder's over all its sources together (see
  "Curves of the final model" in section 7); `area_results.txt` is written only for `pooled` (per-area results of
  each source still count for its fitness).
- Small val sets make a noisy fitness: with equal weights a source with a few hundred images moves `best.pt` as much
  as one with tens of thousands. Weigh it down rather than let its noise pick the epoch.

`test.py` accepts the same yaml: it tests the target's val set by default, `--source <name>` another source's,
each at its own `resize` (and in gray with `to_gray: 1`; `--invert` for the other IR polarity, section 12).

### Implementation (`utils/mixed_data.py`)

- `MixedConfig`: parses and validates the yaml; points `data['train']` / `data['val']` at the target for code that reads
  them.
- `WeightSchedule`: per-epoch weights (`step` or `linear` between points at `epoch` or `progress`).
- `MixedDataset`: the per-source `LoadImagesAndLabels` behind one index; each item is `(index, augmentation seed)`;
  re-seeds Python and NumPy before building the sample (restoring them when running in the main process).
- `MixedSourceSampler`: per epoch, exact quotas `round(w_k x epoch_size)` (largest remainder); each source is an endless
  stream of seeded shuffled passes; the draw for epoch e is a pure function of (seed, config, e), so resume and loader
  rebuilds need no sampler state; DDP: each rank takes every world_size-th item. `plan()` and `summary()` report it;
  `signature()` is stored in checkpoints and compared on `--resume`.
- `create_mixed_dataloader`, `create_val_dataloader`, `measure_sources`, `usage_totals` / `usage_report`.
- `train.py`: chooses the multi-source loader when `train_sources` is present; refuses `--image-weights` and `--rect`.
- `test.py`: tests the target's val set (or `--source NAME`) at its own `resize`.
- Usage counters: `LoadImagesAndLabels.stats` is a shared-memory tensor with one row per worker (no write races):
  samples, frames loaded, labels, labels shrunk below 2 px.

---

## 9. Native-scale loading and augmentation

**Purpose.** Upstream resizes every frame so its long side equals `--img-size`, so the same object gets different pixel
sizes on different cameras (a 640x480 camera is enlarged 2x at `--img-size 1280`, a 1280x720 one halved at 640).
When cameras see objects at the same pixel scale, that destroys the size information. Native scale keeps objects at
their real pixel size: `--img-size` becomes the training crop size, and validation / deployment run on full frames.

**Usage.** In the data yaml, `resize:` per source (or as the default, also in a stock yaml): `fit` (upstream),
`native` (never resized), or a scale factor (e.g. `0.5`) for a source whose objects are at a different pixel scale
(estimate it from the median box size of comparable objects). Optional hyp keys `scale_min` / `scale_max` set the zoom
augmentation. Deploy with `detect.py --img-size <camera long side>`: frames are then padded to a multiple of 32 and
never resized, matching validation.

### How it works

- **Native-scale mosaic.** Training samples are `--img-size` crops: a 4-tile mosaic where each frame is offset at
  random within its tile, or with probability `fg_crop_prob` placed so one of its objects is in view (the stock mosaic
  anchors each frame's corner at the mosaic centre, which with large frames almost never shows objects near the frame
  centre: 60% empty samples in a synthetic test). Without mosaic (e.g. `--close-mosaic` epochs) a sample is an
  `--img-size` crop of the frame (object-aware), not a downscaled frame.
- **Validation** uses full frames: each batch is padded to its largest frame, rounded up to the stride, without
  resizing (1280x720 -> 1280x736), i.e. what `detect.py --img-size 1280` feeds the model. Autoanchor uses native
  object sizes.
- **Fill mosaic.** Along an axis where frames are shorter than `--img-size` (640x480 frames at 1280 on both axes; the
  720 px height of 1280x720 frames at 1280), a 4-tile mosaic would leave much of the sample grey. Along that axis the
  mosaic canvas is instead cut into cells the size of the frame, laid out from the random mosaic centre (up to
  `mosaic_max_cells` cells per axis). Only cells that can end up in the sample are loaded: with no rotation / shear /
  perspective, the sample reaches at most `img_size * (0.5 / smallest zoom + translate)` from the canvas centre. The
  sampled image always goes to a cell overlapping the centre of the view, so it is seen.

  Measured on synthetic JPEG frames (one CPU core, data loading only; `hyp.scratch.tiny.yaml`; zoom = scale
  augmentation, below):

  | Frames | `--img-size` | Zoom | Images per sample | ms per sample | Empty samples | Grey |
  |---|---|---|---|---|---|---|
  | 1280x720 | 640 | stock 0.5-1.6 | 4.4 | 26 | 9% | 0% |
  | 1280x720 | 1280 | stock 0.5-1.6 | 10.0 | 81 | 5% | 2% |
  | 1280x720 | 1280 | 0.8-2.0 | 7.6 | 70 | 15% | 0% |
  | 640x480 | 640 | stock 0.5-1.6 | 7.7 | 22 | 4% | 2% |
  | 640x480 | 1280 | stock 0.5-1.6 | 32.0 | 104 | 0% | 6% |
  | 640x480 | 1280 | 0.8-2.0 | 18.8 | 73 | 0% | 6% |

  For comparison, the stock 4-tile mosaic on images resized to `--img-size` uses ~5.5 images per sample. Zooming in
  shows less of the scene per sample, hence more empty samples with zoom up to 2x (raise `fg_crop_prob` if that
  matters). If data loading cannot keep up with the GPU, use more `--workers` or a lower `mosaic_max_cells`.

### Scale augmentation: `scale_min` / `scale_max`

The stock zoom is `uniform(1 - scale, 1.1 + scale)`, i.e. 0.5-1.6x with `scale: 0.5`, which can shrink objects of a
few pixels to almost nothing. At native scale, set the zoom range explicitly in the hyp yaml:

```yaml
scale_min: 0.8   # little zoom-out: small objects stay visible
scale_max: 2.0   # the largest zoom the deployment camera uses
```

The zoom is then sampled log-uniformly (zooming in and out by the same factor equally likely). Without these keys
the stock behaviour is unchanged. Labels that augmentation shrinks below 2 px are dropped by YOLOv7: the per-epoch
data log counts them per source (`objects shrunk < 2 px`).

### Implementation (`utils/datasets.py`)

- `parse_resize`; `load_image` scales by the factor instead of fitting to `img_size`.
- `load_mosaic_native` (used for `native` / factor sources instead of `load_mosaic` / `load_mosaic9`): random offsets,
  `fg_crop_prob` placement, fill mosaic (`_mosaic_cuts`), reach-based cell skipping (`_mosaic_reach`).
- `load_crop`: the no-mosaic crop.
- `loaded_shapes()` gives autoanchor the object sizes as loaded (`utils/autoanchor.py`).
- `random_perspective(scale_range=...)`: log-uniform zoom with `scale_min` / `scale_max`; labels shrunk below 2 px are
  counted.
- `expected_images_per_sample`: expected frames per sample from the mosaic geometry, for the data plan.

---

## 10. Repeat-factor sampling

**Purpose.** With many unbalanced classes, frames with rare classes are trained on too rarely. Repeat-factor sampling
(LVIS, Gupta et al. 2019) shows them more often, gently and without dropping any frame.

**Usage.** `repeat_factor_threshold: t` in a multi-source data yaml (per source or as the default; off by default).
Each frame gets r = max(1, max over its classes of √(t / f_c)), f_c = fraction of the source's frames containing class
c. Classes in fewer than t x frames of the source are boosted: a class 100x below the threshold is repeated about 10x.
Choose t so that t x (frames in the source) is the frame count below which a class should be boosted (e.g. t = 0.01
with 2,000 frames: classes in fewer than 20 frames). Run `tools/class_audit.py` first to see the class frequencies,
and evaluate with `--freq-groups`. With `epoch_size: target`, `--epochs` counts passes over the longer, boosted
stream.

**Implementation.**
- `utils/mixed_data.py: repeat_factors` computes r per frame from the source's labels.
- `MixedSourceSampler`: a source with repeat factors has a repeat-factor stream: each pass holds frame i floor(r_i)
  times plus a fixed number of extra copies drawn (seeded) in proportion to the fractional parts, so every pass has the
  same length and the stream stays deterministic.
- Mosaic, mixup and paste-in partners of that source are drawn in proportion to r as well
  (`utils/datasets.py: _partners`, `_partner`, via `partner_cum_weights`); otherwise the boost would only reach the
  sampled frame, a small part of each mosaic.
- The data plan and the start-up log show the boost per source.

**Measured** (synthetic, 20 classes with Zipf-like frequencies, t = 0.1): the share of the rarest classes' objects in
training samples rose 1.5-3.2x, the most frequent class's fell to 0.9x.

---

## 11. Knowledge distillation

**Purpose.** Train `yolov7-tiny` (student) with guidance from a larger, more accurate YOLOv7 (teacher) trained on the
same classes.

**Usage.** `train.py --teacher teacher.pt [--distill-weight 1.0]` (also `train_aux.py` for auxiliary-head students).
Example: `scripts/train_distill.sh`. The teacher can be a P5 model (yolov7, yolov7x) or a P6 model (W6, E6, D6, E6E;
then `--img-size` must be a multiple of 64).

**Implementation (`utils/distill.py: Distiller`).**
- The teacher is loaded fused, in eval mode, without gradients, and run on every training batch.
- Each student output level is paired with the teacher level of the same stride, cell by cell and anchor by anchor;
  the student takes the teacher's anchors (`sync_anchors`), and autoanchor is skipped.
- Loss terms, scaled with the detection loss's gains and level balance: objectness KL divergence on every cell; class
  KL divergence and box squared error (centre offset in the cell, log width / height) weighted by teacher objectness.
  Total loss = detection loss + `--distill-weight` x distillation loss.
- Not 1 - IoU for boxes: IoU has a kink where boxes coincide, so its gradient did not vanish when student and teacher
  were identical (checked); the squared error's does.
- Logged per epoch: `distill loss (box, obj, cls)`, TensorBoard `train/distill_*`; objectness and class terms are KL
  divergences (0 = the student matches the teacher).

---

## 12. IR polarity inversion, grayscale and JPEG compression

**Purpose.** IR cameras record white-hot or black-hot, and a dataset is often skewed to one polarity. Inverting
frames during training teaches both. RGB frames can supplement scarce IR data once colour, a signal IR does not have,
is removed. Cameras and video links often deliver JPEG / video-compressed frames, while synthetic or curated training
data is clean; compressing those sources' frames during training closes that gap.

**Usage** (data yaml: per source, or top-level as the default for every source; a stock `train:` / `val:` yaml takes
the top-level keys too):

| Key | Default | Meaning |
|---|---|---|
| `px_inversion_prob` | 0 | chance a training frame is inverted: 255 - value, inside the frame minus its `inversion_border` |
| `inversion_border` | none | `{top, bottom, left, right}` in pixels of the original frame, left un-inverted (an IR camera's black border, which is not exactly 0 and would turn white). **Required** when `px_inversion_prob` > 0 (all 0 if there is no border); missing or misspelt keys stop training with an error naming the source |
| `to_gray` | 0 | chance a training frame is converted to gray (3 equal channels); `1.0` also converts the source's val frames |
| `jpeg_prob` | 0 | chance a training frame is JPEG re-encoded (encoded and decoded again with OpenCV): blocking, ringing and colour bleeding |
| `jpeg_quality` | `[30, 95]` | `[low, high]` quality range (1 worst - 100 best), a random integer quality per frame; one number for a fixed quality |
| `jpeg_stage` | `sample` | where JPEG is applied. `sample`: once, on the final training sample (after mosaic, mixup, perspective, HSV and paste-in, like the sensor profile's JPEG step). `image`: on each image as it is loaded, before the mosaic (the behaviour before this key existed: a mosaic loads 4-9 full frames, so several times the CPU) |

```yaml
train_sources:
  - name: ir                 # target: IR camera, mostly white-hot
    path: /data/ir/images/train
    val: /data/ir/images/val
    target: true
    weight: 60
    px_inversion_prob: 0.5   # half the frames shown black-hot
    inversion_border: {top: 12, bottom: 12, left: 8, right: 8}
  - name: rgb                # RGB frames as extra data: colour is not available in IR
    path: /data/rgb/images/train
    weight: 40
    to_gray: 1.0
  - name: sim                # clean rendered frames; the cameras' video link compresses theirs
    path: /data/sim/images/train
    weight: 10
    jpeg_prob: 0.5
    jpeg_quality: [25, 80]
```

- Measure the border once per camera: the widest dark band on each side, rounded up a few pixels. A band left
  inverted becomes a bright frame edge the model can learn as a cue. The border is given in original pixels and
  scaled with `resize`.
- Gray and inversion act per frame when it is loaded, before mosaic and the other augmentations, also during
  `--close-mosaic`: gray first, then inversion. The HSV augmentation keeps gray frames gray.
- JPEG, `jpeg_stage: sample` (default): once on the final training sample, after every other augmentation (the order
  a camera works in: sensor, then encoder). Its 8 x 8 blocks lie on the grid the model sees, at the training scale
  (with `resize: native` and no zoom, the frame's own scale). The chance and quality are per sample; a mosaic's cells
  are compressed together.
- JPEG, `jpeg_stage: image`: on each frame as loaded, i.e. at its native size with `resize: native`, at the resized
  size with `fit` or a factor, before mosaic and zoom, so artefacts are scaled with the frame
  as when a compressed frame is resized for the model. The chance and quality are drawn per frame (a mosaic mixes
  compressed and clean cells). Most of the work is wasted: a mosaic loads 4 (or 9) full frames and keeps about a
  quarter of each. Measured on 1280 x 1024 frames, 43 ms per sample without JPEG: 65 ms with `image`, no measurable
  cost with `sample`. With the dataloader CPU-bound this shows as a more intermittent GPU. Kept to compare against the
  earlier runs.
- Use it to match training data to how the deployed cameras deliver frames: set it on clean sources (synthetic,
  lossless or high-quality open-source data) and pick `jpeg_quality` around what the cameras or video link produce.
  On sources that are already compressed, recompressing adds little, so leave it off there.
- Cost: an encode and decode per affected frame or sample, about 2 ms at 640 x 640, 5 ms at 1024 x 1024 and 19 ms at
  1920 x 1920 per CPU core.
- Validation sees the frames as recorded (gray when `to_gray: 1`). `test.py --invert` tests the other polarity: every
  val frame inverted inside its border (the border must be set). Run `test.py` with and without `--invert` to check
  that both polarities are detected.
- Inversion is meant for IR; on a grayed RGB source it gives "negative" images that look like neither polarity, so
  leave it off there unless an experiment shows it helps.
- The start-up log shows each source's settings (`to_gray ..., px_inversion_prob ... (border ...)`, `jpeg_prob ...,
  jpeg_quality [..], jpeg_stage ...`).

**Implementation.**
- `utils/datasets.py: load_image` (the one place every training path loads a frame: mosaic, native-scale crops,
  mixup, paste-in, close-mosaic) converts to gray, then inverts, on a copy, so RAM-cached images stay as recorded.
  `_load_image` is the former body; image caching uses it. With `jpeg_stage: image` it then JPEG-compresses with
  `jpeg_compress` (OpenCV `imencode` / `imdecode`); with `sample`, `LoadImagesAndLabels.__getitem__` does, as the last
  training step. `parse_jpeg` validates `jpeg_prob` and `jpeg_quality`, `parse_jpeg_stage` the stage (also at
  start-up, per source).
- `invert_region` scales the border from original pixels to the loaded size (`resize: fit` or a factor).
  `parse_inversion` validates probability and border; `MixedConfig` calls it at start-up so a bad source fails before
  any data is loaded.
- Augmentation draws use Python's `random`, seeded like the other augmentations, so seeded runs stay
  reproducible; with both keys at 0 no random number is drawn and stock runs are unchanged.
- In validation (`augment=False`) a fraction is ignored: frames are gray only with `to_gray: 1` and inverted only with
  `--invert` (`invert_all`). JPEG compression is training only.

**Checked** through the full training pipeline (mosaic, crops, zoom), every frame inverted, synthetic IR frames with
a noisy dark border: 0.00% of sample pixels came from an inverted border with `inversion_border` set (native, `fit`
and `0.5`), against 16-19% with the border set to 0.

---

## 13. Sensor-profile augmentation

**Purpose.** Open-source and curated data rarely looks like your sensor. It is often sharper, less noisy, or
compressed differently. The annotation software measures a sensor's look as a *training profile*: edge sharpness
across x and y, noise per brightness level (with its texture and colour speckle), and the JPEG quality spread, plus
optional tone and stripes. This augmentation puts that look on the training samples of the sources you choose.

It adds **only what the source lacks**. For each source dataset (and modality), a calibration file records the
dataset's own blur, fine-detail level and noise after the training pipeline's rescale by s. The augmentation then adds
the Gaussian blur that brings the source's detail curve (contrast-normalised power at fine frequencies) down to the
sensor's, split over x / y like their edge widths, and (sensor − source(s)) noise variance, both times a random factor
in `profile_jitter`. The sensor's noise is its frame-pair curve (two consecutive frames, aligned, the stillest pairs).
Last comes one JPEG pass at a quality drawn from the sensor's deciles, skipped when every dataset in
the sample is already stored below that quality. `utils/sensor_aug.py` is vendored unchanged from the annotation
software, so both sides compute the same thing.

**Usage.**

1. Export the sensor's training profile from the annotation software ("Download for training", format
   `sensor_aug/3`). It is one JSON per sensor and modality, and carries the sensor's detail curve and its own noise
   correction through its codec (`noise_gain`). Older profiles still load: without a detail curve (format 2) the blur
   comes from edge widths only, which under-blurs by about 20%; without `noise_gain` (format 1) the added noise comes
   out too weak. Both are warned at start-up: download the profile again.
2. Calibrate the sources once. Calibrations do not depend on the sensor: one folder serves every profile. This reads the training selection's tiles (the windows training reads,
   already clipped to `valid_region`). It is exhaustive by default, uses one process per core, and is resumable
   (finished datasets are skipped):

   ```shell
   python tools/calibrate_curated.py --data data/mixed/curated_pretrain.yaml \
       --out calib                 # writes calib/<dataset>.<modality>.json (plain sources: <source>.json)
   python tools/calibrate_curated.py ... --dry-run     # what would be calibrated, and how many frames
   ```

   Sources calibrated: those with `sensor_profile`, else the curated sources, else every source but the target
   (`--source a b` to choose). `--n 2000` samples 2000 frames per dataset instead of reading all of them. Time: about 0.5 s per
   1024 x 768 frame per core (6 scales). `--profile` is optional and only notes the datasets already stored
   below that sensor's JPEG quality (their JPEG step is skipped). Calibrations made by an older `sensor_aug`
   (format `sensor_aug_source/1` or `/2`, or `version` below the vendored one) still load, but measure the source the
   old way. A warning names their folders at start-up: recalibrate into a new `--out` folder (or with
   `--overwrite`; without it, existing files are skipped).
3. Set the keys on the sources it should change. Never set them on the sensor's own data:

| Key | Default | Meaning |
|---|---|---|
| `sensor_profile` | off | profile JSON path, or a list `[{profile: a.json, weight: 2}, {profile: b.json, weight: 1}]`: one sensor drawn per sample (all its mosaic cells), with probability weight / sum of weights. Adding a sensor is one more entry. Per source only: never on the sensor's own data. A profile whose `modality` differs from a curated source's is refused at start-up |
| `profile_source_params` | required | folder of calibrations: curated sources look up `<dataset>.<modality>.json`, plain sources `<source name>.json` (or name the file itself). Datasets without a file get no profile; their names are logged once at start-up |
| `profile_prob` | 0.8 | chance a training sample gets the profile (the rest stay as they are) |
| `profile_steps` | `[blur, noise, jpeg]` | any of `blur`, `noise`, `jpeg`, `tone` (lightness histogram and colour cast matched to the sensor), `stripes` (fixed-pattern row / column noise). Vignetting is never applied |
| `profile_jitter` | `[0.75, 1.25]` | random factor on the added blur and noise, per sample |

`profile_*` keys can also be set at the top level as defaults. A stock `train:` yaml takes all of them at the top
level.

```yaml
profile_source_params: calib          # top-level default for the sources below
train_sources:
  - name: camA                         # the sensor itself: no profile
    path: /data/camA/images/train
    val: /data/camA/images/val
    target: true
    weight: 40
  - name: open_vehicles
    type: curated
    root: /raid/curated_dataset
    variant: bal50
    modality: rgb
    weight: 60
    sensor_profile: profiles/camA.rgb.json
    profile_prob: 0.8
```

- The profile goes on **last**: after mosaic, zoom, mixup, HSV and paste-in, and before flips. Everything it measures
  lives on the sensor's pixel grid: blur in pixels, noise per pixel, JPEG's 8 x 8 blocks. A real sensor has the same
  per-pixel look whatever an object's scale.
- s is the total scale from the source's pixels to the sample's: the load resize (1 for `native`, the factor, or
  each image's own factor for `fit`, averaged over the sample's pixels) times the zoom of `random_perspective`.
  Outside the calibrated range (0.5 to 1.6), the nearest end is used.
- Mosaic cells keep their own dataset's calibration (a region mask, warped with the image). Grey padding is never
  touched. With mixup, the dominant mosaic's mask is used. Paste-in objects take the calibration of the pixels they
  land on.
- `jpeg_prob` and `sensor_profile` on the same source are refused, because both compress. Validation and test data
  are never changed.
- Cost: each dataset in the sample is degraded only inside its own cells (plus a blur margin), so the cost hardly
  depends on how many datasets a mosaic holds. It is about 40 ms per sample at 640 x 640 and about 150 ms at
  1280 x 1280, per CPU core. Watch GPU utilisation, and lower `profile_prob` or add workers if the loader falls
  behind.
- Check the result with `tools/inspect_sample.py` (it builds samples with the profile) next to real sensor frames.

**Implementation.**
- `utils/sensor_aug.py` is vendored unchanged from the annotation software (`apply`, `calibrate`, the estimators).
  Update it by copying the new version over; its file formats are versioned (profiles `sensor_aug/3`, calibrations
  `sensor_aug_source/3` with a `version`; older formats still read, with the start-up warnings above).
- Checked on real footage (tests/test_sensor_real_frames.py; frames of a CC BY 3.0 drone video as the sensor, the
  same frames downscaled x3 as the source) and in a known-answer test on CODrone frames (a known blur + JPEG as the
  sensor, other frames as the source). At strong blur (σ 1.2) the added blur came within 0.03–0.08 of the true value
  at every scale; the previous edge-width method was about 0.25 short. At weak blur (σ 0.6) it
  came out up to about 0.1 short (within the known scene-content error).
- At start-up, datasets where the detail curve and the edge widths disagree beyond what scene content explains are
  logged (the detail curve is used).
- `utils/sensor_profile.py`:
  - `parse_sensor` validates the keys at start-up: files, modality, steps, jitter, and refuses a profile without
    calibrations.
  - `SensorSpec.bind` gives each item a region-mask id (its dataset; 255 means no calibration) and logs the missing
    datasets.
  - `SensorAug.apply` draws a profile and a NumPy generator from Python's `random`, so seeded runs stay reproducible.
  - `Meta` carries the mask, the zoom and the load scales through the pipeline.
- `utils/datasets.py`:
  - `__getitem__` decides per sample (`profile_prob`) and builds a `Meta` only then.
  - `_paste` (native mosaics and crops), `load_mosaic` / `load_mosaic9` (`fit`) and the letterbox path write the mask.
  - `random_perspective` warps it (nearest neighbour, outside = 255) and records s.
  - The profile is applied after paste-in.
  - `CuratedImagesAndLabels.sensor_keys` gives each item's dataset.
  - With the keys absent no random number is drawn, so stock runs are unchanged.
- `tools/calibrate_curated.py` groups each curated selection by dataset and calls `sensor_aug.calibrate` with the
  tiles' windows. Each file is written atomically when its dataset is done.

## 14. Tools, scripts and example configs

| Path | What |
|---|---|
| `tests/`, `.github/workflows/tests.yml` | Test suite and its CI workflow ([What was tested](#what-was-tested)) |
| `tools/class_audit.py` | Class x size audit from label files and image headers (see below) |
| `tools/inspect_sample.py` | Shows how training loads one image: its label file, the labels training uses (cache), its size as cached and loaded, the frame with its labels drawn, and augmented samples built around it (for an object that looks unlabelled in `train_batch*.jpg`) |
| `tools/pretile_curated.py` | Pre-tiles curated sources: each tile of a large image stored once (JPEG quality 100 4:4:4, or lossless WebP with `--format webp`), read via `tile_cache:` instead of decoding the whole image (section 8) |
| `tools/calibrate_curated.py` | Calibrates source datasets for the sensor-profile augmentation: one file per curated dataset and modality (or per plain source), exhaustive and resumable (section 13) |
| `tools/propose_weights.py` | Proposes `train_sources` weights for a purpose (generalist, balanced, finetune, specialist), as shares of the samples, frames loaded or objects, with a fixed share for simulated sources (section 8) |
| `python -m utils.mixed_data` | Dry run of a multi-source config: the data plan without training (section 8) |
| `cfg/training/yolov7-tiny-p2.yaml` | yolov7-tiny with a fourth, stride-4 (P2) output for small objects: 6.05M parameters, 14.6 GFLOPs at 640 (stock 13.0), 4x the predictions before NMS. Layers 0-76 equal yolov7-tiny's, so `yolov7-tiny.pt` transfers to all but the P2 branch and the detection layer; the objectness loss weights become P2-P5 [4, 4, 1, 0.4] (`utils/loss.py: obj_balance`) |
| `data/mixed/template.yaml` | Commented multi-source template (target camC, supplementary camA / camB, IR / RGB, simulated and curated examples) |
| `data/mixed/curated_pretrain.yaml` | Pretraining on curated open-source vehicles with an equal budget per variant, cameras as weight-0 val sources |
| `data/mixed/1_...` to `6_...` | Experiment ladder (below) |
| `scripts/train_mixed_ladder.sh` | Trains and tests the ladder with identical settings (`STEPS="1 5 6"` for a subset) |
| `scripts/train_default.sh`, `train_weighted.sh`, `train_distill.sh`, `train_transfer_head.sh` | Example training commands (`train_transfer_head.sh`: `--transfer-head` / `--class-map` examples) |
| `data/class_map_example.yaml` | `--class-map` file: checkpoint class -> data yaml class(es) |

### Class audit: `tools/class_audit.py`

Per class: frames containing it and its frequency group (rare / common / frequent), instances, instances by size of
the smallest box side in pixels (as training sees them: native size, or the source's resize factor), and instances per
source. Shows which classes have enough examples big enough to tell apart, which need repeat-factor sampling, and which
may be better merged into a parent class. Reads label files and image headers only.

```shell
python tools/class_audit.py --data data/mixed/template.yaml          # train_sources or train: yaml
python tools/class_audit.py --data data.yaml --label-folder-name labels --bins 7 12 16 --csv audit.csv
python tools/class_audit.py --data data.yaml --hierarchy hierarchy.yaml   # also totals per coarse class
```

Options: `--split train|val`, `--bins` (size bin edges, px; default 7 12 16), `--min-identifiable N` (flag classes
with fewer than N instances in the largest bin; default 10), `--hierarchy` (yaml mapping fine class names to coarse
class names, e.g. `{sedan: car, pickup: car}`), `--csv` (also write the table to a file).

`--by-source` (with `--img-size`, default 640) adds, per class and source, the median smallest box side as training
sees it (native or the source's `resize` factor) and as stock YOLOv7 would (each frame's long side resized to
`--img-size`), with the spread of those medians across sources (largest / smallest). A spread near 1x means the class
appears at a consistent pixel size on every camera; stock resizing typically widens it, since each camera is shrunk by
its own factor. Use it to check that native-resolution training keeps scale consistent, or to set per-source `resize`
factors where cameras see the same objects at different sizes.

### Experiment ladder

Each step changes one thing, so comparing neighbours isolates its effect:

| Config | Data loading | Compare with | Isolates |
|---|---|---|---|
| `1_default_target.yaml` | stock, target camera only | | |
| `2_default_pooled.yaml` | stock, all cameras pooled | 1 | adding the other cameras naively |
| `3_proportional_fit.yaml` | multi-source, no weighting, resized | 2 | source-local mosaic, shuffling/seeding, target anchors |
| `4_proportional_native.yaml` | multi-source, no weighting, native scale | 3 | native scale |
| `5_weighted_native.yaml` | multi-source, weighted, native scale | 4 | weighting |
| `6_weighted_native_rfs.yaml` | as 5, plus repeat-factor sampling | 5 | oversampling rare classes |

---

## What was tested

**Automated tests** (`tests/`, run by GitHub Actions on every push and pull request, `.github/workflows/tests.yml`; CPU,
synthetic frames with known objects, about 5 minutes):

```bash
pip install pytest
python -m pytest tests                 # everything
python -m pytest tests -m "not slow"   # without the end-to-end train.py / test.py runs
```

| File | Checks |
|---|---|
| `tests/test_mixed_loader.py` | `check_dataset` names every missing path with its source and key; the training loader as `train.py` builds it: samples per source match the weights every epoch, linear / step schedules, mosaic / mixup / paste-in partners stay within the source, every visible object keeps its label, frames used equally often, same batches with 0 or 2 workers and after resume, `--close-mosaic` rebuild, proportional sampling, `epoch_size` (total / target / source / int), DDP ranks, repeat-factor sampling; `val_policy:` parsing and errors, `combine` (mean / geomean / min), pooled metrics led by the large val set; fitness smoothing windows (a lone spike loses to a good stretch, no window across the `--close-mosaic` switch, the short close-mosaic window, fewer epochs than the window, resume state); JPEG settings per source (`jpeg_stage` default and per-source override, bad values refused), `jpeg_stage: image` compresses each loaded frame, `sample` only the final sample, exactly once |
| `tests/test_labels.py` | a same-size label edit (class id, swapped files) rebuilds the cache; an image whose label file repeats a line is kept with its other labels, and a cache built by the old rule is rebuilt; `class_audit.py --by-source` scale spread; a failed cache write leaves the old cache intact; caches deleted at exit and on SIGTERM, not by an exiting worker; native and fit samples (mosaic, crop, zoom, mixup, paste-in) keep every visible label, and every label box is on an object; `fg_crop_prob`; mosaics mixing polygon and box labels; polygon -> box; pooled folders; label cache rebuilt for changed labels or another label folder (one shared cache file, label files of the same size); missing label folder / files |
| `tests/test_propose_weights.py` | measurement statistics (mean, sd, relative standard error and its reading, frames, zero mean); `--measure-report` leaves the proposal as it was and writes / prints the uncertainty; `--measure-seed` (0 the default, others reproducible); `--object-compensation-power`: omitted and 1 identical, 0 as `--balance-by samples`, 0.5 the geometric middle, invalid values refused; label caches of a measuring run deleted on exit, kept with `--keep-cache`; generalist shares (simulated share fixed, sqrt of frames, small sources held at `--max-repeat`), `--max-repeat` caps after rounding, `--sim-final`, finetune / specialist, errors, auto target, frames balancing against the frames per sample training uses, the written yaml accepted by training; per-source `share:` / `share_final:` (generalist, finetune, specialist, errors); curated sources' counts and fingerprints |
| `tests/test_curated.py` | curated sources on a synthetic `curated_dataset/` (parquet index and annotations): variants, budgets, modality, datasets / domains, `query:`; labels (vehicles only, the 50% in-window rule across tile edges, valid regions, `vehicle_class`), samples with ignore regions skipped; every vehicle labelled in the frames as loaded; val spec (`eval_variant`, fixed `max_samples` subset); fingerprint check; config errors; in the mixed training loader (shares, labels through mosaic) and as a val loader; as the target; `tools/pretile_curated.py` (dry run, which windows are tiled by how fast each format decodes: JPEG, uncompressed, slow, 16-bit / palette / CMYK; one-channel tiles of grayscale images; resume) and `tile_cache:` (WebP: the same pixels as the original window; JPEG, the default: within a few grey levels; really read from the tile, labels unchanged, a changed window is a miss) |
| `tests/test_sensor_profile.py` | sensor-profile augmentation: in the mixed loader, every sample of the profiled source gets the sensor's noise and no other source does; the tone step follows the sensor's lightness; config errors; the region mask matches the canvas through the native, `fit` 4- and 9-tile mosaics and follows rotation / zoom; padding untouched; training only; `profile_prob` 0 / 1 with mixup; seeded samples identical; curated per-dataset calibrations with a missing one logged and skipped; the mixed loader keeps every label; `tools/calibrate_curated.py` writes and resumes; fixed-image cases shared with the annotation software, formats 1 and 3 (exact hash with the same OpenCV / NumPy, statistics within tolerance otherwise); start-up warnings for stale calibrations and profiles |
| `tests/test_sensor_real_frames.py` | sensor-profile augmentation on real footage (`tests/data/real_frames`, CC BY 3.0, credits there): calibration fills the scales from the law, the blur plan's regression value, and `apply` brings the source's detail curve to the sensor's at s 0.5 and 1 |
| `tests/test_transfer.py` | `--transfer-head`: 1 -> 6 classes with a class map, 6 -> 1 by name, and one parent into several subclasses from a yaml map file give the checkpoint's box / objectness and mapped class outputs exactly; unmapped classes keep the fresh initialisation; mismatched heads and bad maps refused |
| `tests/test_iou.py` | IoU helpers without `.prod()`: identical values to the `.prod(2)` versions, GIoU / CIoU / DIoU equal to torchvision's; no `.prod(` left in the torch loss / metric code |
| `tests/test_ota.py` | OTA assignment: identical to upstream on dense scenes with duplicate candidates; saturated (fp16 / fp32 sigmoid of 1) confident detections matched as unsaturated ones; no targets on CPU; non-square images; no autograd graph |
| `tests/test_models.py` | yolov7-tiny and the P2 config: strides, loss weights, both losses, output shapes, pretrained weight transfer; NWD values and the box-loss blend; NWD assignment (stock unchanged, more positives for small objects); Wise-IoU v3 (value, running mean in training only); slide loss weights; new losses off by default; training steps with all of them (incl. `nwd_assign`) |
| `tests/test_parity.py` (`slow`) | `tools/propose_weights.py --balance-by objects --measure 64`: the same printout and yaml as the baseline's; the learning-rate code (`utils/train_settings.py`) against 3ef5d82's inline loop, every group at every iteration of a 60 x 40-batch run through the 1000-iteration warmup floor, cosine and linear, fresh and from restored groups; batch 64 (accumulation 1) with loader workers and smoothing 5 over 6 epochs; parity with a baseline revision (`PARITY_BASE`, default `3ef5d82`, as a git worktree): generalist (AdamW, `val_policy` geomean with weights, smoothing), fine-tune from its `best.pt`, `--weights` with an unstripped checkpoint, `--resume` from a mid-run checkpoint; each compared exactly (model, EMA and optimizer state of every checkpoint, `results.txt`, `source_results.txt`, `fitness_smooth.txt`, `data_usage.txt`), also with every new setting given at its legacy value; `--val-start` leaves the run identical |
| `tests/test_train_smoke.py` (`slow`) | `--dry-run`: forecast learning rates equal the ones the same command then logs in training (every group and epoch, across the warmup end), weight decay as in the optimizer, the same data plan, no training files, refused with `--resume`; its warnings (zero-sample source, whole run in warmup, checkpoint overrides); no checkpoint model stays referenced after startup (stripped, legacy mid-run, `--fresh-start`, `--fresh-start --transfer-head`, `--resume`); `--fresh-start --transfer-head` takes the head from the EMA (raw model made different, classes reordered) as from the stripped checkpoint; restored optimizer groups with a different `lr0` (warned; warmup to the checkpoint's `initial_lr`, then the hyp's); an edited hyp file on `--resume` (warned, `hyp.yaml` kept); `--val-start` comparison after a resume, written once; killed after the epoch's logs but before `last.pt`, recovered without duplicate rows; `test.py` without `torch.jit.trace` (untraced, same metrics); killed while validating a middle / the final epoch (scripted scores): plain `--resume` loses that validation and another window wins, `--resume --recover-validation` matches the uninterrupted run (results, windows, `best.pt`, the multi-source sampler's next draws), a second resume adds nothing, an older checkpoint resumes as usual; `--patience` with smoothing: upstream's rule stops before the first window, `--patience-after-window` after the first window plus N epochs (simulated with the smoother, and in `train.py`); `--weights` with a mid-run checkpoint warns and restores its state, `--fresh-start` trains exactly as from it stripped, `--resume --fresh-start` refused; weight decay (upstream's value at global batch 16 / 64 / 128 / 256 with and without the explicit legacy keys, `fixed`, another reference batch) and in the optimizer's groups; warmup length (legacy floor, explicit floor and cap, none); per-group learning rates (biases included) during warmup, at its end and after, and the legacy floor still holding; `start_evaluation` rows and combined fitness, random states restored; `train.py` with a multi-source yaml (schedule, `simulated`, `--close-mosaic`, `--save-period`, `nwd`, `nwd_assign`) and `test.py` on it; the P2 model on a plain yaml with `iou_loss: wiou` and `slide: 1`, two seeded runs identical; pretraining on a curated source (nc 6) with a weight-0 camera source validated, the final test (curated and folder `test:` sets, a broken one reported as FAILED without failing the run), `test.py --source` on the curated val and `--task test` on its test split, then a fine-tune with `--transfer-head --class-map`; a run killed during its final validation keeps the final epoch's weights and `--resume` finishes it; `val_policy:` (`geomean` with weights, `pooled`) with a target without a val: per-source and combined fitness in `source_results.txt`, the geomean row recomputed from the per-source rows, `best.pt` the very weights of the best epoch; final-model plots in the run folder, per `val_policy` source, and after a `--patience` stop; `best_curves` pools the sources' curves and moves `PR_curve.png` last; `smooth: 2` with `--close-mosaic 1` (`fitness_smooth.txt` windows, `best.pt` the very weights of the best window's best epoch, `recent/` removed); a val set with more classes than the model stops before training, `--single-cls` trains; `data.yaml`, `epoch_times.txt` and `run_info.yaml` written; `--patience` early stop ends the run normally |

**Earlier manual checks**, all on CPU with synthetic data (generated frames with known objects; real camera data and
GPUs were not available):

- Stock pipeline unchanged: a seeded 2-epoch run reproduces the pre-change `results.txt` exactly (re-checked after each
  change to the data loading).
- Seeded runs are reproducible, with and without multi-source data, native scale, distillation, repeat-factor
  sampling, IR inversion and grayscale; the multi-source data stream is identical with 0 or more workers and across
  resume and loader rebuilds.
- Multi-source quotas are exact every epoch and follow weight schedules; the per-epoch log matches them. Sources with
  several paths are pooled (train and val).
- Per-area AP matches pycocotools; frames per sample predicted by the data plan match measurements within ~0.5.
- Distillation gradients vanish when student and teacher are identical; distillation losses fall during training;
  P5 and P6 teachers pair correctly with the tiny student.
- Label caches: naming, validity check, deletion on normal end, Ctrl+C and SIGTERM.
- IR inversion: the border is untouched and the inside inverted, at native size and resized, also through mosaic and
  zoom; ~50% of training frames inverted at `px_inversion_prob: 0.5`; val untouched except with `--invert`; missing /
  bad borders refused. `to_gray`: 27% of frames gray at 0.3, every train and val frame at 1.0; gray then inverted
  composes correctly.

## Known limitations

- **Not tested on GPU, in multi-GPU (DDP) mode or on real data.** Run a short smoke test first.
- `train_aux.py` does not support multi-source data, native scale, the training recipe options or cache deletion.
- Native-scale validation uses full frames: about 2.3x the memory per image of a 640 crop at 1280x720 (the validation
  batch is 2x `--batch-size`).
- Resumed runs are not bit-identical to uninterrupted ones (fp16 checkpoints).
- `--evolve` is untested with the new options, and `--fitness-area-weights` is refused with it.
- Repeat-factor sampling is only available through a multi-source data yaml (a single source works).
- Sensor-profile augmentation: tested on synthetic frames and stub profiles, not yet on a real profile or the real
  curated data; check `tools/inspect_sample.py` samples against real sensor frames before a long run. Calibration
  reads files with OpenCV (EXIF rotation ignored, as training's PIL reader does), training with PIL: 16-bit files are
  shifted to 8 bits by OpenCV but percentile-stretched by `utils/curated.py: read_window`, so calibrations of 16-bit
  datasets are approximate.
- Curated sources: tested on a synthetic `curated_dataset/` built to the curation repo's schema, not on the real one
  (check the logged selection sizes against the repo's report first). Samples with ignore regions are skipped, not
  masked. `variant:` uses a copy of the repo's variant list: set `curation_repo:` if the repo's list changed.

## Citation

YOLOv7 is by Chien-Yao Wang, Alexey Bochkovskiy and Hong-Yuan Mark Liao:

```
@inproceedings{wang2023yolov7,
  title={{YOLOv7}: Trainable bag-of-freebies sets new state-of-the-art for real-time object detectors},
  author={Wang, Chien-Yao and Bochkovskiy, Alexey and Liao, Hong-Yuan Mark},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2023}
}
```

```
@article{wang2023designing,
  title={Designing Network Design Strategies Through Gradient Path Analysis},
  author={Wang, Chien-Yao and Liao, Hong-Yuan Mark and Yeh, I-Hau},
  journal={Journal of Information Science and Engineering},
  year={2023}
}
```
