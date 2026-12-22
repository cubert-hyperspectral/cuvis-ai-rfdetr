# cuvis-ai-rfdetr

[RF-DETR](https://github.com/roboflow/rf-detr) — Roboflow's real-time detection
transformer — wrapped as a [CUVIS.AI](https://github.com/cubert-hyperspectral)
plugin for object / foreign-object detection and instance segmentation on RGB
and false-color renderings of hyperspectral data.

Nodes:

- inference wrappers `RFDETRDetector`, `RFDETRSegmenter`;
- an in-graph training pair `RFDETRTrainable` + `RFDETRCriterionLoss`, with the
  val mAP `RFDETRMapMetric` and the score map `RFDETRScoreMap`;
- false-colour input builders `PercentileComposite`, `ScalarMinMaxBandSlice`;
- the spectral shell gate `SamShellGate`;
- `CarlSegmenter` (CARL 61-band hyperspectral segmenter, optional).

Plus training transforms for `cuvis-ai-augment`'s `AugmentationCompose`
(`cuvis_ai_rfdetr.transforms`). Several of these are general-purpose and are
planned to move to other ecosystem repos — see [Planned moves](#planned-moves).

## Licensing scope

This plugin wraps the **Apache-2.0 tier** of RF-DETR. For detection that is
`nano | small | medium | large`; the whole **segmentation** tier
(`nano … 2xlarge`) ships under Apache-2.0 and is fully exposed. The RF-DETR
detection **XL / 2XL** checkpoints are distributed under the non-open Roboflow
Platform Model License and are **not** included, wrapped, or downloaded by
this package. See `NOTICE` for attribution.

## Install

```bash
pip install "cuvis-ai-rfdetr @ git+https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr.git@v0.7.0"
```

Dependencies pull in the RF-DETR **core (inference) tier** only. The `rfdetr`
import happens lazily on the first `forward`, so pipelines can be built,
validated, and visualized without it. Add the `[train]` extra for the
in-graph training nodes (`rfdetr[train]`).

## Inference nodes: `RFDETRDetector` / `RFDETRSegmenter`

| Port | Direction | Type / shape | Description |
| --- | --- | --- | --- |
| `rgb_image` | input | `float32 [B, H, W, 3]` | RGB / false-color frame; values 0–1 or 0–255 (auto-detected) |
| `scores` | output | `float32 [B, H, W, 1]` | Detector: box regions filled with `max(existing, confidence)`. Segmenter: per-pixel `max(instance_mask × confidence)` |
| `detections` | output | `list` | Per-image list of `{"xyxy": [x1, y1, x2, y2], "confidence": float, "class_id": int}` |
| `anomaly_score` | output | `float32 [B]` | Image-level score (see `score_reduction`) |

Shared hyperparameters:

- `checkpoint_path` (`str | None`) — fine-tuned weights, passed to the RF-DETR
  model's `pretrain_weights`; `None` loads the official COCO-pretrained
  weights for the variant.
- `variant` (`str`, default `"medium"`) — detector: `nano | small | medium |
  large`; segmenter additionally `xlarge | 2xlarge`.
- `threshold` (`float`, default `0.5`) — confidence threshold for `predict`.
  Note: when downstream scoring uses the dense map (`top_frac_mean`), this
  threshold is part of the score definition — keep it at the evaluation
  protocol's value.
- `resolution` (`int | None`) — input resolution forwarded to the RF-DETR
  constructor; `None` keeps the class default.
- `checkpoint_loader` (`"constructor"` default / `"from_checkpoint"`) — where
  the model *configuration* comes from when loading a fine-tuned checkpoint.
  `"from_checkpoint"` delegates to `rfdetr.RFDETR.from_checkpoint`: class and
  configuration come from the checkpoint, **falling back to class defaults for
  fields it does not carry — including resolution** (fine-tuned checkpoints do
  not necessarily record their training resolution). The two loaders can yield
  materially different scores from the same checkpoint — match the loader your
  reference results were produced with.
- `tiling` (`"tiled"` default / `"whole"`), `tile_rows` (405), `row_starts`
  (`(0, 291, 582)`), `nms_iou` (0.5) — `"tiled"` splits each frame into
  full-width row strips, runs the model per strip, offsets results back, and
  NMS-merges boxes (the segmenter merges strip mask-maps by pixelwise max),
  reproducing tiled evaluation protocols for tall lane crops.

Parity hyperparameters (byte-faithful reproduction of evaluation harnesses
built around per-tile JPEG files and top-fraction image scores):

- `jpeg_roundtrip` (`bool`, default `False`) + `jpeg_quality` (default 95) —
  route every model input (each tile in `"tiled"` mode, the frame in
  `"whole"` mode) through an in-memory PIL JPEG encode/decode before
  prediction. Deliberately lossy: harnesses that persist tiles as `.jpg`
  make the compression part of the score definition; this reproduces their
  scores exactly (byte-identical to a disk save/reopen; pin your Pillow
  version for cross-environment reproducibility).
- `class_filter` (`int | None`) — keep only this `class_id`, dropped before
  NMS/paste/scoring (single-foreground-class protocols).
- `score_reduction` (`"max_conf"` default / `"top_frac_mean"`) + `top_frac`
  (default 0.001) — `"top_frac_mean"` scores an image as the mean of the top
  `top_frac` fraction of the score map with the integer-floor top-k rule
  (e.g. exactly 400 px of a 987×405 map), directly comparable to dense
  segmentation models scored the same way.

Segmenter speed hyperparameters (`RFDETRSegmenter` only). `fast_paste` is on
by default because it changes no number; the other three are opt-in:

| Hparam | Default | What it does | Output vs default |
| --- | --- | --- | --- |
| `fast_paste` | `True` | Combines all instance masks of a prediction with one masked max on the input image's device, instead of one boolean-indexed write per instance into a CPU canvas. `False` restores the per-instance CPU paste. | bit-identical |
| `gpu_input` | `False` | Hands each frame to rfdetr as a `[0, 1]` float tensor on the input's device, quantized exactly like the uint8 frame, instead of copying it to a CPU uint8 NumPy array that rfdetr then copies back. Not combinable with `jpeg_roundtrip`. | bit-identical (rfdetr 1.10, CUDA) |
| `precision` | `"fp32"` | `"fp16"` / `"bf16"`: rfdetr's `model.inference(dtype=...)` exports and casts the network once, when the model is built. Needs CUDA. | rounding: pixels at a downstream threshold can flip |
| `jit_trace` | `False` | `torch.jit.trace` of the exported network (rfdetr's `model.inference(compile=True)`) for its fixed `1 × 3 × resolution × resolution` input; removes the Python overhead of the forward pass. Traces on the first frame (a few seconds). torch 2.16 removed `torch.jit.trace`: there the node logs a warning and runs the network untraced. | as `precision` |

The node never reads the source image rfdetr can attach to its predictions,
so it passes `include_source_image=False` whenever the installed rfdetr
accepts it. This saves one frame copy per call and leaves the predictions
unchanged.

### TensorRT backend (`RFDETRSegmenter`)

`backend="tensorrt"` runs a TensorRT engine compiled from the network in
place of the PyTorch network. rfdetr's own preprocessing (uint8 / 255,
bilinear resize without antialias, mean / std) and post-processing
(`model.model.postprocess`, `scores > threshold`) run around it unchanged,
so everything after the network (`tiling`, `class_filter`, paste, NMS,
`score_reduction`) behaves as with `backend="torch"`.

| Hparam | Default | What it does |
| --- | --- | --- |
| `backend` | `"torch"` | `"tensorrt"`: run this machine's TensorRT engine. Needs CUDA and the `tensorrt` package. `jit_trace` does not apply. |
| `precision` | `"fp32"` | With `backend="tensorrt"` it selects the engine. `"fp32"` is TensorRT's default float build, which allows TF32 math like the PyTorch default after `import rfdetr`. `"fp16"` uses the FP16 builder flag, which needs TensorRT 10. |
| `engine_dir` | `None` | Where the engines are kept; `None` means `<checkpoint_path>.trt/`. Each checkpoint's engines go into a subfolder named after its fingerprint. |

An engine only runs on the GPU and the TensorRT version it was built with,
so it is built once per machine. With cuvis-ai-core 0.18.5 or later the
node builds a missing engine itself when the pipeline loads
(`prepare_inference`, called by `restore-pipeline`, `LoadPipeline` and
`LoadPipelineWeights` once the pipeline sits on its device). The build takes
a few minutes and happens once per checkpoint, precision and GPU; it is
logged at start and end. Concurrent loads of the same engine wait for one
build (a file lock per engine), and a failed build raises one error that
names the manual command. The network is exported with rfdetr's own ONNX
exporter and compiled with the TensorRT Python API; the folders, the lock
and the build record follow cuvis-ai-core's `utils.trt_engine`, which every
TensorRT node shares. To build ahead of time:

```bash
python -m cuvis_ai_rfdetr.trt_engine build-pipeline pipeline.yaml   # every backend: tensorrt segmenter
python -m cuvis_ai_rfdetr.trt_engine build --checkpoint W.pth --variant large --resolution 504 --precision fp16
```

Engine files are named
`<precision>_r<resolution>_<GPU>-sm<capability>_trt<TensorRT version>.engine`,
so the engines of several machines can share one directory. A new engine
goes to `<checkpoint_path>.trt/<fingerprint>/` (or `<engine_dir>/<fingerprint>/`),
where the fingerprint is the first 16 hex digits of the checkpoint's MD5, so
retrained weights saved under the same name get their own engines. When
that folder is not writable, the engine goes to the cuvis-ai model cache:
`<model cache>/trt_engines/rfdetr/<fingerprint>/`, where the model
cache is `$CUVIS_MODEL_CACHE_DIR` (set by the CUVIS.NEXT runtime) or
`~/.cuvis_runs/model_cache`. The lookup tries the fingerprint folder, then
the 0.5.1 location directly in `<checkpoint_path>.trt/` (or `engine_dir`),
then the model cache (the fingerprint folder and the flat one). Each engine has a `.json` build record next to it.
The node refuses an engine whose record names a different checkpoint; run
the `build` command with `--force` (it builds into the fingerprint folder)
or delete the old engine. Without a CUDA device the loader skips the engine,
so a CPU-only machine can still load the pipeline, and its first frame
reports the missing device.

TensorRT and `onnx` (needed for building) come with the optional
`tensorrt` extra, not with the base install:

```bash
pip install "cuvis-ai-rfdetr[tensorrt] @ git+https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr.git@<tag>"
```

The extra pins TensorRT 10.15.1.29. The wheel has to match torch's CUDA,
and the extra picks it by platform: `tensorrt-cu13` on Linux aarch64
(Jetson Thor-class, CUDA 13 torch), `tensorrt-cu12` on Windows and
Linux x86_64 (CUDA 12 torch). The aarch64 wheels need glibc 2.35 or newer
(Ubuntu 22.04+). On a Jetson with CUDA 12 (JetPack 6), use JetPack's own
TensorRT instead of the extra. On other combinations, install the matching
`tensorrt-cu12` / `tensorrt-cu13` 10.x wheel yourself. TensorRT 11 no longer
builds fp16 engines. The PyPI `-libs` packages download the real wheel
(~2 GB) from https://pypi.nvidia.com at install time.

Since cuvis-ai-core 0.18.1 a plugin manifest can request extras: a
manifest such as `rfdetr_seg_trt.yaml` with `extras: [tensorrt]`, listed by
the `backend: tensorrt` pipelines only, makes the composed environment of
those pipelines install TensorRT, and only theirs. With an older core,
install TensorRT into the composed environment by hand; that install is
lost when the environment is composed anew.

Example: RF-DETR-Seg-L at 504 px on a Jetson AGX Thor. The network takes
29 ms in PyTorch fp32, 20 ms as a TensorRT fp32 engine and 6 ms as a TensorRT
fp16 engine. Results differ from PyTorch only by rounding, so pixels whose
score sits at a downstream threshold can flip.

The wrapped model manages its own device placement and is intentionally not a
registered submodule: `node.to(...)` does not move it.

## Input builder: `PercentileComposite`

`cube [B, H, W, C] float32` + `wavelengths [B, C] int32` → `rgb_image
[B, H, W, 3]` float32 (integer-valued 0–255).

Selects the channels nearest to `bands_nm` (nearest integer wavelength,
ties break low), stretches each band independently between its
`p_low`/`p_high` percentiles **over the full frame**, clips, and quantizes
with `*255 + 0.5`. This is arithmetic-identical to JPEG tile exporters, so a
downstream uint8 conversion (the detector/segmenter input path) recovers the
exact bytes such an exporter would have written. Crop before this node, tile
after it (the nodes' `tiling` does that).

- `bands_nm` (default `(650.0, 550.0, 450.0)`), `p_low` (1.0), `p_high` (99.0)

## In-graph training: `RFDETRTrainable` + `RFDETRCriterionLoss`

`RFDETRTrainable` registers the LW-DETR module as a real submodule — its
parameters are visible to `GradientTrainer`, weights round-trip through
pipeline save/load, and Roboflow `.pth` checkpoints load via
`checkpoint_path`. `RFDETRCriterionLoss` wraps RF-DETR's `SetCriterion`
(Hungarian matcher + cls/bbox/giou and mask losses) as a loss node;
`functional.targets_from_mask` builds DETR targets from integer masks.
Requires the `[train]` extra.

`RFDETRTrainable(multiclass_targets=True)` turns each mask class id `c > 0`
into DETR label `c - 1` (e.g. COCO categories 1/2/3 → model classes 0/1/2);
the default keeps the single-class behaviour (all foreground = label 0).

### Training like RF-DETR's own trainer (trainrun YAML, CUVIS.NEXT)

These options make a pipeline training run feed and update the model the way
RF-DETR's trainer does. All are off by default.

| piece | how |
| --- | --- |
| class head sized from a class list | `class_names` on `RFDETRTrainable`, `RFDETRCriterionLoss` and `RFDETRMapMetric`; `target_class_id` is the label of every object in the single-class case (`1` for `["fo-background", "fo"]`) |
| JPEG inputs | `jpeg_roundtrip` / `jpeg_quality` on `RFDETRTrainable` (for recipes trained on JPEG files); detaches and goes through numpy, so no gradient reaches anything upstream of the node's input while enabled |
| RF-DETR's transforms and batch padding | `native_transforms: true`; the train / val transforms come from RF-DETR's own builder with the variant's train config (square resize, multi-scale, `do_random_resize_via_padding`); `aug_config` picks the augmentation: `null` = the installed RF-DETR's default, `"rfdetr_1_8"` = the Albumentations default RF-DETR used before 1.9 (needs the `augment` extra); same no-gradient restriction as `jpeg_roundtrip` above |
| fixed-row evaluation tiles | `eval_tile_rows` / `eval_row_starts` (training crops come from an upstream crop transform) |
| per-layer learning rates and EMA | `optimizer: {name: rfdetr_adamw}` in the trainrun; `ema_decay` / `ema_tau` and `lr_encoder` / `lr_vit_layer_decay` / `lr_component_decay` on `RFDETRTrainable` (defaults: RF-DETR's train config) |
| best checkpoint by mAP over live and EMA weights | `RFDETRMapMetric` as a metric node, checkpoint `monitor: MapMetric/best_mAP_50_95`, `mode: max`; single-process validation, each DDP rank reports its own shard's mAP (no cross-rank merge) |
| gradient clipping, accumulation, mixed precision | the trainrun's `gradient_clip_val` (0.1), `accumulate_grad_batches`, `precision` |
| prediction from the saved run | `RFDETRSegmenter(checkpoint_loader="pipeline", checkpoint_path=<run>/saved/trainrun_pipeline.pt)`; takes the settings from the run's yaml and the weights the metric recorded as best |
| prediction from the training graph itself | `RFDETRScoreMap` on the training node's `outputs` and `ema_outputs`, with the node's input image as `reference`, and `variant`, `resolution`, `tile_rows` / `row_starts` set to the training node's `variant`, `resolution`, `eval_tile_rows` / `eval_row_starts`; a `[B, H, W, 1]` map like `RFDETRSegmenter`'s `scores`, at val, test and inference only, so the same pipeline trains and predicts. `stream: ema` needs `ema_decay` on the training node; without it the map shows the live weights for the whole run, with one warning in the log |

`rfdetr_adamw` is registered in cuvis-ai-core's optimizer registry when the
training node's module is imported. It is a bridge until core lets a node
contribute learning-rate groups and EMA itself; it then goes away.

The node's own epoch-end EMA update is deferred to the next epoch's first
forward (the live weights do not change in between); the run's last epoch has
no next epoch, so without help that final update never happens. When you build
the trainer in Python, pass `cuvis_ai_rfdetr.training.EmaFinalEpochFlush()` in
its callbacks to apply it at the real epoch boundary, as RF-DETR's own trainer
does. A trainrun YAML cannot add callbacks of its own (its `callbacks:` block
takes checkpoint, early stopping and learning-rate monitor settings only), so a
run from `restore-trainrun` or CUVIS.NEXT still ends one averaging step short
until cuvis-ai-core takes the weight average from the training config.

The same options in a training graph (segmentation medium, two classes):

```yaml
- name: RFDETR
  class_name: cuvis_ai_rfdetr.node.rfdetr_trainable.RFDETRTrainable
  hparams:
    dataset_dir: "."
    variant: medium
    segmentation: true
    resolution: 624
    class_names: [fo-background, fo]
    target_class_id: 1
    jpeg_roundtrip: true
    native_transforms: true
    eval_tile_rows: 405
    eval_row_starts: [0, 291, 582]
    ema_decay: 0.993
    ema_tau: 100
- name: MapMetric
  class_name: cuvis_ai_rfdetr.node.rfdetr_map_metric.RFDETRMapMetric
  hparams: {variant: medium, segmentation: true, resolution: 624, class_names: [fo-background, fo]}
- name: ScoreMap
  class_name: cuvis_ai_rfdetr.node.rfdetr_score_map.RFDETRScoreMap
  hparams: {variant: medium, resolution: 624, class_filter: 1, tile_rows: 405, row_starts: [0, 291, 582]}
```

`ScoreMap` takes `RFDETR.outputs.outputs`, `RFDETR.outputs.ema_outputs` and the image wired to
`RFDETR.inputs.rgb_image` (as `reference`). If the graph crops its input, cuvis-ai-augment's
`ScoreUncrop` places the map back into the full frame, which is the output CUVIS.NEXT shows.

## More input builders: `ScalarMinMaxBandSlice`

- `ScalarMinMaxBandSlice(bands_nm=(640, 550, 470))` — `cube` + `wavelengths` →
  `rgb_image [B, H, W, 3]` in [0, 1]: ONE min / max over the whole cube (band
  ratios preserved), then the three bands nearest `bands_nm`. Use it when a
  checkpoint was trained on that recipe; it is not the same image as a
  per-channel stretch (`FixedWavelengthSelector(norm_mode="per_frame")`).

## Ensembles and gating: cuvis-ai built-ins and `SamShellGate`

`ScoreFusion`, `ScoreIntersection` and `FixedPCAProjection` were removed in 0.6.0; they are cuvis-ai
built-ins since cuvis-ai 0.19.1:

| up to 0.5.x | cuvis-ai built-in |
| --- | --- |
| `ScoreFusion(mode)` (`a`, `b`) | `cuvis_ai.node.fusion.ScoreMapFusion(mode)`, any number of maps on its `scores` input |
| `ScoreIntersection` | `ScoreMapFusion(mode="min")` |
| `FixedPCAProjection(projection_path=...)` | `cuvis_ai.node.dimensionality_reduction.FixedPCAProjection` |

The built-in replacements need cuvis-ai 0.19.1 or later; the automatic rewrite below needs
cuvis-ai 0.21.0 or later.

cuvis-ai's `migrate-plugin-nodes` rewrites a pipeline and its `.pt` (the `min`, `max` and `mean`
modes bit for bit). It refuses `gmean` (the old `ScoreFusion` default) and `wmean`; rewrite those
to `ScoreMapFusion` by hand. For ensembles feed un-thresholded maps (segmenter `threshold` ≈ 0.05)
and threshold the fused map once downstream.

- `SamShellGate(reference, threshold_deg)` — `scores [B, H, W, 1]` in and out; zero the scores where the
  raw-cosine spectral angle of the pixel's full spectrum (`cube`) to a fixed
  reference spectrum exceeds `threshold_deg`; drops look-alike objects with a
  different spectrum. Illumination-scale invariant.

## Optional: `CarlSegmenter`

CARL (IMSY-DKFZ) ViT-Adapter / UperNet semantic segmentation on the full
cube (`cube` + `wavelengths`) → `scores` (probability of `score_class`) +
`labels` (argmax map). CARL itself is imported lazily from `carl_repo` on the
first forward, so pipelines build without it. Speed knobs: `precision`
(`bf16` default), `band_step` (every k-th band), `compile` (+
`compile_cache_dir` for a warm inductor cache). The checkpoint is loaded with
`torch.load(weights_only=True)`, so it may hold only tensors, containers and
plain values; for a trusted checkpoint that holds more, re-save its
`state_dict` with `torch.save` and point `checkpoint_path` at that file.

## Training transforms for `AugmentationCompose`

`cuvis_ai_rfdetr.transforms` registers extra transforms with
`cuvis-ai-augment`'s registry; list the module in the compose node's
`extra_transform_modules` and use the names like built-in transforms. All
apply per sample with probability `prob`, draw from the compose's shared
generator (seeded runs are reproducible) and keep the mask aligned.

| name | what it simulates | key hparams |
| --- | --- | --- |
| `RandomMultiScaleResize` | RF-DETR's native multi-scale training sizes | `scales` or `resolution` / `patch_size` / `num_windows` |
| `RandomZoom` | camera height change (zoom out onto a median canvas / crop and enlarge) | `scale_range` (0.5, 2.0) |
| `RandomShading` | uneven or missing light (smooth darkening field on all bands) | `strength_range`, `grid` |
| `RandomGammaContrast` | tone-curve changes | `gamma_range`, `contrast_range` |
| `RandomGaussianBlur` | defocus | `sigma_range` |

`cuvis-ai-augment` is not a pip dependency of this plugin (it is released by
git tag); importing `cuvis_ai_rfdetr.transforms` without it raises a clear
error.

## Plugin manifest

The repository root ships a local-path manifest (`plugins.yaml`) exposing all
nodes. Released consumers should pin the git source instead (the nodes after
`PercentileComposite` ship from v0.5.0):

```yaml
name: rfdetr
repo: "https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr.git"
tag: "v0.7.0"
package_name: cuvis-ai-rfdetr
capabilities:
  - class_name: cuvis_ai_rfdetr.node.rfdetr_detector.RFDETRDetector
  - class_name: cuvis_ai_rfdetr.node.rfdetr_segmenter.RFDETRSegmenter
  - class_name: cuvis_ai_rfdetr.node.rfdetr_score_map.RFDETRScoreMap
  - class_name: cuvis_ai_rfdetr.node.percentile_composite.PercentileComposite
  - class_name: cuvis_ai_rfdetr.node.scalar_minmax_bandslice.ScalarMinMaxBandSlice
  - class_name: cuvis_ai_rfdetr.node.sam_shell_gate.SamShellGate
  - class_name: cuvis_ai_rfdetr.node.carl_segmenter.CarlSegmenter
```

The training nodes cannot be built without the plugin's `train` extra, so they go into a second
manifest that asks for it (`augment` adds the Albumentations for `aug_config="rfdetr_1_8"`). A
training pipeline lists both, `plugins: [rfdetr, rfdetr_train]`:

```yaml
name: rfdetr_train
repo: "https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr.git"
tag: "v0.7.0"
package_name: cuvis-ai-rfdetr
extras: [train, augment]
capabilities:
  - class_name: cuvis_ai_rfdetr.node.rfdetr_trainable.RFDETRTrainable
  - class_name: cuvis_ai_rfdetr.node.rfdetr_loss.RFDETRCriterionLoss
  - class_name: cuvis_ai_rfdetr.node.rfdetr_map_metric.RFDETRMapMetric
```

`package_name` lets the per-pipeline child env of CUVIS.NEXT install the plugin.
`RFDETRScoreMap` ships from v0.7.0. It needs no extra, so it is in the first manifest.

## Example: tiled false-color pipeline (nodes only)

```yaml
nodes:
  composite:
    class_name: cuvis_ai_rfdetr.node.percentile_composite.PercentileComposite
    hparams: { bands_nm: [650.0, 550.0, 450.0] }
  segmenter:
    class_name: cuvis_ai_rfdetr.node.rfdetr_segmenter.RFDETRSegmenter
    hparams:
      checkpoint_path: runs/ft/checkpoint_best_total.pth
      variant: medium
      checkpoint_loader: from_checkpoint   # reproduce a from_checkpoint-based harness
      threshold: 0.02
      tiling: tiled
      jpeg_roundtrip: true     # reproduce a JPEG-tile evaluation harness
      class_filter: 1
      score_reduction: top_frac_mean
connections:
  - { source: composite.outputs.rgb_image, target: segmenter.inputs.rgb_image }
```

## Planned moves

Several nodes here are general-purpose and only live in this repo so the
walnut deploy pipelines could ship together. Tracked moves:

| what | destination | issue |
| --- | --- | --- |
| `RandomZoom`, `RandomShading`, `RandomGammaContrast`, `RandomGaussianBlur` | `cuvis-ai-augment` | #13 |
| `SamShellGate` (→ generic `SpectralAngleGate`) | `cuvis-ai` builtins | #14 |
| `ScalarMinMaxBandSlice` (optional: `PercentileComposite`) | `cuvis-ai` builtins | #15 |
| `CarlSegmenter` | new `cuvis-ai-carl` plugin | #16 |
| `_compat.base_kwargs` (core < 0.15 shim) | delete once the core floor is ≥ 0.15 | #17 |

Moves happen in the destination first; pipelines and consumer manifests switch
over; the code is removed here last. Done: `ScoreFusion`, `ScoreIntersection` and
`FixedPCAProjection` (cuvis-ai 0.19.1; removed here in 0.6.0).

## Tests

```bash
uv run --no-sources --locked --extra dev pytest tests/ -m "not slow" -q
uv run --no-sources --locked --extra dev ruff format --check cuvis_ai_rfdetr tests
uv run --no-sources --locked --extra dev ruff check cuvis_ai_rfdetr tests
```

The suite runs with only `cuvis-ai-core`, `cuvis-ai-schemas`, and `torch`
installed (no `rfdetr` required); forward paths are covered with a mocked
backbone. GPU / rfdetr-dependent smokes are marked `slow`.

## License

Apache-2.0 — see `LICENSE` and `NOTICE`.
