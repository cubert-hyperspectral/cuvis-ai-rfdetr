"""RF-DETR instance-segmentation node wrapping the official Roboflow ``rfdetr`` package."""

from __future__ import annotations

import inspect
import math
import os
from typing import Any

import torch
from cuvis_ai_core.node.node import Node
from cuvis_ai_schemas.enums import NodeCategory, NodeTag
from cuvis_ai_schemas.execution import Context
from cuvis_ai_schemas.pipeline import PortSpec
from loguru import logger
from torch import Tensor

from cuvis_ai_rfdetr._compat import base_kwargs
from cuvis_ai_rfdetr.functional import (
    jpeg_roundtrip as _jpeg_roundtrip,
)
from cuvis_ai_rfdetr.functional import (
    max_paste_masks,
    nms_rows,
    to_uint8_frames,
    to_unit_frames,
    top_frac_mean,
)

#: Maps the ``variant`` hparam to the segmentation model class exported by
#: :mod:`rfdetr`. The whole segmentation tier ships under Apache-2.0 (unlike
#: detection, where XL / 2XL are platform-licensed), so all sizes are exposed.
_SEG_VARIANT_CLASS_NAMES: dict[str, str] = {
    "nano": "RFDETRSegNano",
    "small": "RFDETRSegSmall",
    "medium": "RFDETRSegMedium",
    "large": "RFDETRSegLarge",
    "xlarge": "RFDETRSegXLarge",
    "2xlarge": "RFDETRSeg2XLarge",
}

#: Maps the ``precision`` hparam to the dtype handed to rfdetr's ``model.inference``.
_PRECISION_DTYPES: dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}

#: Network backends: rfdetr's PyTorch network, or a TensorRT engine built from it.
_BACKENDS = ("torch", "tensorrt")
#: ``precision`` values a TensorRT engine can be built with.
_TRT_PRECISIONS = ("fp32", "fp16")


class RFDETRSegmenter(Node):
    """Single-frame instance segmentation using the official Roboflow RF-DETR-Seg.

    Same design as :class:`~cuvis_ai_rfdetr.node.rfdetr_detector.RFDETRDetector`
    (lazy ``rfdetr`` import, fine-tuned weights via ``checkpoint_path``,
    tiled or whole-frame inference), but wraps the **segmentation** tier and
    rasterizes per-instance masks instead of boxes:

    - ``scores`` ``[B, H, W, 1]`` — per-pixel max of ``instance_mask x confidence``
      over all detected instances (directly comparable to a segmentation
      model's probability map). Falls back to box fill if the underlying
      result carries no masks.
    - ``detections`` — per-image list of ``{"xyxy", "confidence", "class_id"}``.
    - ``anomaly_score`` ``[B]`` — max instance confidence per image.

    In ``"tiled"`` mode each full-width row-strip is segmented independently;
    strip mask-scores are pasted back at their row offset (pixelwise max) and
    boxes are NMS-merged, mirroring the tiled evaluation protocol.

    Inference speed: instance masks are combined on the input's device by
    default (``fast_paste``, bit-identical to the per-instance paste);
    ``precision``, ``jit_trace``, ``gpu_input`` and the TensorRT ``backend`` are
    opt-in (see ``__init__``).

    .. note::
       **A pipeline ``.pt`` is not self-contained for this node.** The network
       is built when the pipeline loads (``backend="tensorrt"``) or on the
       first frame (``backend="torch"``), and its weights are read from
       ``checkpoint_path``. The rfdetr wrapper is not a registered submodule,
       so ``save_to_file`` writes no RF-DETR weights into the pipeline ``.pt``.
       Both ``checkpoint_loader`` values read that file: ``"constructor"``
       builds the configured ``variant`` and loads the checkpoint's weights
       into it, ``"from_checkpoint"`` takes the architecture from the
       checkpoint (``rfdetr.RFDETR.from_checkpoint``). So ``checkpoint_path``
       has to resolve wherever the pipeline loads; keep the checkpoint with
       the pipeline.

       With ``backend="tensorrt"`` the engine depends on the checkpoint too: it
       is looked up next to it (``<checkpoint>.trt/``) or in ``engine_dir``,
       then in the cuvis-ai model cache, and a missing engine is built from the
       checkpoint at load, which needs a writable folder in one of those places.

       Weights that travel inside the pipeline ``.pt`` come from training with
       :class:`~cuvis_ai_rfdetr.node.rfdetr_trainable.RFDETRTrainable`, which
       registers the network as a submodule, so its weights round-trip through
       ``save_to_file`` and pipeline loading. Embedding the inference nodes'
       weights together with their architecture arguments, so their ``.pt`` is
       standalone, is a known future enhancement.
    """

    _category = NodeCategory.MODEL
    _tags = frozenset(
        {
            NodeTag.IMAGE,
            NodeTag.RGB,
            NodeTag.SEGMENTATION,
            NodeTag.DETECTION,
            NodeTag.ANOMALY,
            NodeTag.INFERENCE,
            NodeTag.TORCH,
        }
    )

    INPUT_SPECS = {
        "rgb_image": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, 3),
            description="RGB / false-color image [B, H, W, 3] in float32 "
            "(value range 0-1 or 0-255; auto-detected).",
        ),
    }

    OUTPUT_SPECS = {
        "scores": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, 1),
            description="Per-pixel instance-mask score map [B, H, W, 1]: "
            "max(mask_i * confidence_i) over instances, background 0.",
        ),
        "detections": PortSpec(
            dtype=list,
            shape=(),
            description="Per-image list of detection dicts "
            "{'xyxy': [x1, y1, x2, y2], 'confidence': float, 'class_id': int}.",
        ),
        "anomaly_score": PortSpec(
            dtype=torch.float32,
            shape=(-1,),
            description="Image-level score [B]: max instance confidence "
            "(default), or the mean of the top-fraction pixels of the score "
            "map when score_reduction='top_frac_mean' (0.0 when empty).",
        ),
    }

    def __init__(
        self,
        checkpoint_path: str | None = None,
        variant: str = "medium",
        threshold: float = 0.5,
        resolution: int | None = None,
        tiling: str = "tiled",
        tile_rows: int = 405,
        row_starts: tuple[int, ...] = (0, 291, 582),
        nms_iou: float = 0.5,
        jpeg_roundtrip: bool = False,
        jpeg_quality: int = 95,
        class_filter: int | None = None,
        score_reduction: str = "max_conf",
        top_frac: float = 0.001,
        checkpoint_loader: str = "constructor",
        fast_paste: bool = True,
        precision: str = "fp32",
        jit_trace: bool = False,
        gpu_input: bool = False,
        backend: str = "torch",
        engine_dir: str | None = None,
        checkpoint_node: str = "RFDETR",
        checkpoint_stream: str = "auto",
        **kwargs: Any,
    ) -> None:
        """Configure the segmenter without loading any weights yet.

        Parameters mirror ``RFDETRDetector``; ``variant`` selects the
        segmentation tier size (``nano`` … ``2xlarge``, all Apache-2.0), and
        ``checkpoint_path`` points at fine-tuned RF-DETR-Seg weights (the
        ``.pth`` written by RF-DETR's own trainer) for weight transfer.

        Reproduction note — ``checkpoint_loader`` decides where the model
        *configuration* comes from, and the same checkpoint can yield
        materially different scores between the two loaders:

        - ``"constructor"`` (default): build the configured ``variant`` at
          the given ``resolution`` (or the class default when ``None``) and
          load the checkpoint's weights into it.
        - ``"from_checkpoint"``: delegate to ``rfdetr.RFDETR.from_checkpoint``
          — model class and configuration come from the checkpoint itself,
          falling back to **class defaults for fields the checkpoint does not
          carry, including resolution** (a fine-tuned checkpoint does not
          necessarily record its training resolution). Use this to reproduce
          harnesses that load checkpoints the same way; ``resolution`` (if
          set) is forwarded as an explicit override, and ``variant`` must
          match the class resolved from the checkpoint.
        - ``"pipeline"``: ``checkpoint_path`` is a pipeline weights file saved by
          a cuvis-ai training run (in CUVIS.NEXT
          ``<run>/saved/trainrun_pipeline.pt``, with its ``.yaml`` beside it).
          The network settings (variant, segmentation, resolution, class list)
          come from the hparams of the :class:`RFDETRTrainable` node named
          ``checkpoint_node`` in that yaml, the weights from that node's state.
          ``checkpoint_stream`` picks the live weights (``"regular"``), the EMA
          weights (``"ema"``), or (``"auto"``, default) the ones an
          :class:`RFDETRMapMetric` in the run recorded as best (``selected_stream``;
          regular when the run has no such record). ``resolution`` (if set)
          overrides the training resolution.

        Parity parameters (for byte-faithful reproduction of evaluation
        harnesses built around per-tile JPEG files and top-fraction image
        scores):

        - ``jpeg_roundtrip`` / ``jpeg_quality``: route each model input
          (every tile in ``"tiled"`` mode, the frame in ``"whole"`` mode)
          through an in-memory JPEG encode/decode before prediction. Lossy
          on purpose — harnesses that persist tiles as ``.jpg`` make the
          compression part of the score definition.
        - ``class_filter``: keep only instances of this ``class_id``
          (drop the rest before pasting/merging), matching harnesses that
          score a single foreground class.
        - ``score_reduction``: ``"max_conf"`` (default) keeps
          ``anomaly_score`` = max instance confidence; ``"top_frac_mean"``
          computes it as the mean of the top ``top_frac`` fraction of the
          pasted score map (integer-floor top-k — e.g. exactly 400 px of a
          987x405 map at 0.001), directly comparable to dense segmentation
          models scored the same way.

        Speed parameters (``fast_paste`` is on by default because it is
        bit-identical; the other three are opt-in):

        - ``fast_paste``: combine all instance masks of one prediction with a
          masked max on the input image's device, instead of one
          boolean-indexed write per instance into a CPU canvas. Same scores
          bit for bit; ``False`` restores the per-instance CPU paste.
        - ``precision``: ``"fp32"`` (default: the network as trained),
          ``"fp16"`` or ``"bf16"``. rfdetr's ``model.inference(dtype=...)``
          exports and casts the network once, when the model is built. Needs a
          CUDA device. Scores change by rounding, so pixels whose score sits at
          a downstream threshold can flip.
        - ``jit_trace``: trace the exported network with ``torch.jit.trace``
          (rfdetr's ``model.inference(compile=True)``) for its fixed
          ``1 x 3 x resolution x resolution`` input, which removes the Python
          overhead of the forward pass. The trace runs once, on the first
          frame (a few seconds). Combines with any ``precision``. torch 2.16
          removed ``torch.jit.trace``: there the node logs a warning and runs
          the network untraced, with the same scores.
        - ``gpu_input``: hand each frame to rfdetr as a float tensor on the
          input's device (quantized exactly like the uint8 frame, see
          :func:`~cuvis_ai_rfdetr.functional.to_unit_frames`) instead of a CPU
          uint8 NumPy array, which skips the device -> CPU -> device round
          trip. Not combinable with ``jpeg_roundtrip``, which encodes the CPU
          frame.

        Network backend:

        - ``backend``: ``"torch"`` (default) runs rfdetr's PyTorch network.
          ``"tensorrt"`` runs a TensorRT engine compiled from the same network
          instead, with rfdetr's own pre- and post-processing around it
          (see :mod:`cuvis_ai_rfdetr.trt_engine`). ``precision`` then selects
          the engine: ``"fp32"`` (TensorRT's default float build, TF32 math
          allowed like the PyTorch default after ``import rfdetr``) or
          ``"fp16"``; ``jit_trace`` does not apply. Engines are specific to one
          GPU and TensorRT version. A missing engine is built when the pipeline
          loads (:meth:`prepare_inference`; a few minutes, once per checkpoint,
          precision and GPU), or beforehand with ``python -m
          cuvis_ai_rfdetr.trt_engine build-pipeline <pipeline.yaml>``. Needs a
          CUDA device and the ``tensorrt`` package (the plugin's ``tensorrt``
          extra).
        - ``engine_dir``: where the engines are kept (default:
          ``<checkpoint_path>.trt/``), each checkpoint's in a subfolder named
          after its fingerprint; when that is not writable, the cuvis-ai model
          cache (see :mod:`cuvis_ai_rfdetr.trt_engine`). Engine file names carry
          the precision, resolution, GPU and TensorRT version, so the engines of
          several machines can share one directory.
        """
        variant_key = str(variant).lower()
        if variant_key not in _SEG_VARIANT_CLASS_NAMES:
            raise ValueError(
                f"RFDETRSegmenter: variant must be one of "
                f"{sorted(_SEG_VARIANT_CLASS_NAMES)}, got {variant!r}."
            )
        threshold = float(threshold)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"RFDETRSegmenter: threshold must be within [0, 1], got {threshold}.")
        if resolution is not None:
            resolution = int(resolution)
            if resolution <= 0:
                raise ValueError(
                    f"RFDETRSegmenter: resolution must be a positive int, got {resolution}."
                )
        tiling = str(tiling).lower()
        if tiling not in ("tiled", "whole"):
            raise ValueError(f"RFDETRSegmenter: tiling must be 'tiled' or 'whole', got {tiling!r}.")
        tile_rows = int(tile_rows)
        if tile_rows <= 0:
            raise ValueError(f"RFDETRSegmenter: tile_rows must be a positive int, got {tile_rows}.")
        row_starts = tuple(int(r) for r in row_starts)
        nms_iou = float(nms_iou)
        if not 0.0 <= nms_iou <= 1.0:
            raise ValueError(f"RFDETRSegmenter: nms_iou must be within [0, 1], got {nms_iou}.")
        jpeg_roundtrip = bool(jpeg_roundtrip)
        jpeg_quality = int(jpeg_quality)
        if not 1 <= jpeg_quality <= 100:
            raise ValueError(
                f"RFDETRSegmenter: jpeg_quality must be within [1, 100], got {jpeg_quality}."
            )
        if class_filter is not None:
            class_filter = int(class_filter)
        score_reduction = str(score_reduction).lower()
        if score_reduction not in ("max_conf", "top_frac_mean"):
            raise ValueError(
                f"RFDETRSegmenter: score_reduction must be 'max_conf' or "
                f"'top_frac_mean', got {score_reduction!r}."
            )
        top_frac = float(top_frac)
        if not 0.0 < top_frac <= 1.0:
            raise ValueError(f"RFDETRSegmenter: top_frac must be within (0, 1], got {top_frac}.")
        checkpoint_loader = str(checkpoint_loader).lower()
        if checkpoint_loader not in ("constructor", "from_checkpoint", "pipeline"):
            raise ValueError(
                f"RFDETRSegmenter: checkpoint_loader must be 'constructor', "
                f"'from_checkpoint' or 'pipeline', got {checkpoint_loader!r}."
            )
        if checkpoint_loader == "pipeline" and checkpoint_path is None:
            raise ValueError(
                "RFDETRSegmenter: checkpoint_loader='pipeline' needs checkpoint_path "
                "(the training run's pipeline .pt)."
            )
        checkpoint_node = str(checkpoint_node)
        checkpoint_stream = str(checkpoint_stream).lower()
        if checkpoint_stream not in ("auto", "regular", "ema"):
            raise ValueError(
                f"RFDETRSegmenter: checkpoint_stream must be 'auto', 'regular' or 'ema', "
                f"got {checkpoint_stream!r}."
            )
        fast_paste = bool(fast_paste)
        precision = str(precision).lower()
        if precision not in _PRECISION_DTYPES:
            raise ValueError(
                f"RFDETRSegmenter: precision must be one of {sorted(_PRECISION_DTYPES)}, "
                f"got {precision!r}."
            )
        jit_trace = bool(jit_trace)
        gpu_input = bool(gpu_input)
        if gpu_input and jpeg_roundtrip:
            raise ValueError(
                "RFDETRSegmenter: jpeg_roundtrip encodes the CPU uint8 frame and cannot be "
                "combined with gpu_input."
            )
        backend = str(backend).lower()
        if backend not in _BACKENDS:
            raise ValueError(
                f"RFDETRSegmenter: backend must be one of {_BACKENDS}, got {backend!r}."
            )
        if backend == "tensorrt":
            if precision not in _TRT_PRECISIONS:
                raise ValueError(
                    f"RFDETRSegmenter: backend='tensorrt' builds engines with precision "
                    f"{_TRT_PRECISIONS}, got {precision!r}."
                )
            if jit_trace:
                raise ValueError("RFDETRSegmenter: jit_trace applies to backend='torch' only.")
        if engine_dir is not None:
            engine_dir = str(engine_dir)

        self.checkpoint_path = checkpoint_path
        self.variant = variant_key
        self.threshold = threshold
        self.resolution = resolution
        self.tiling = tiling
        self.tile_rows = tile_rows
        self.row_starts = row_starts
        self.nms_iou = nms_iou
        self.jpeg_roundtrip = jpeg_roundtrip
        self.jpeg_quality = jpeg_quality
        self.class_filter = class_filter
        self.score_reduction = score_reduction
        self.top_frac = top_frac
        self.checkpoint_loader = checkpoint_loader
        self.fast_paste = fast_paste
        self.precision = precision
        self.jit_trace = jit_trace
        self.gpu_input = gpu_input
        self.backend = backend
        self.engine_dir = engine_dir
        self.checkpoint_node = checkpoint_node
        self.checkpoint_stream = checkpoint_stream

        super().__init__(
            **base_kwargs(kwargs),
            checkpoint_path=self.checkpoint_path,
            variant=self.variant,
            threshold=self.threshold,
            resolution=self.resolution,
            tiling=self.tiling,
            tile_rows=self.tile_rows,
            row_starts=self.row_starts,
            nms_iou=self.nms_iou,
            jpeg_roundtrip=self.jpeg_roundtrip,
            jpeg_quality=self.jpeg_quality,
            class_filter=self.class_filter,
            score_reduction=self.score_reduction,
            top_frac=self.top_frac,
            checkpoint_loader=self.checkpoint_loader,
            fast_paste=self.fast_paste,
            precision=self.precision,
            jit_trace=self.jit_trace,
            gpu_input=self.gpu_input,
            backend=self.backend,
            engine_dir=self.engine_dir,
            checkpoint_node=self.checkpoint_node,
            checkpoint_stream=self.checkpoint_stream,
            **kwargs,
        )

        # Lazily constructed on the first forward; rfdetr manages its own
        # device, so the model must NOT become a registered submodule.
        self._model: Any = None
        # TensorRT engine of the network (backend='tensorrt'), loaded with the model.
        self._engine: Any = None
        # Extra predict() kwargs, resolved once per model from its signature.
        self._predict_kwargs: dict[str, Any] = {}
        self._predict_kwargs_for: Any = None

    def prepare_inference(self) -> None:
        """Load the TensorRT engine once the pipeline is on its device, building it first if it is missing.

        cuvis-ai-core (0.18.2 and later) calls this after the pipeline has moved to its device and again after
        every weights load. The engine depends only on ``checkpoint_path``, so later calls find it loaded and do
        nothing. A missing engine is built on this machine under a file lock (see
        :mod:`cuvis_ai_rfdetr.trt_engine`); a failed build raises one error that names the command to build it by
        hand. The torch backend has nothing to prepare: its network is still built on the first frame. Without a
        CUDA device nothing is prepared either, so a ``backend='tensorrt'`` pipeline still loads on a CPU-only
        machine (for inspection); its first frame then reports the missing device.
        """
        if self.backend != "tensorrt":
            return
        if not torch.cuda.is_available():
            logger.warning(
                f"RFDETRSegmenter {self.name!r}: backend='tensorrt' and no CUDA device; the "
                "TensorRT engine is not prepared and the first frame will fail."
            )
            return
        self._ensure_model()

    def _ensure_model(self) -> Any:
        if self._model is None:
            model = self._build_model()
            if self.backend == "tensorrt":
                self._engine = self._load_engine(model)
            else:
                model = self._apply_inference_options(model)
            self._model = model
        return self._model

    def _load_engine(self, model: Any) -> Any:
        """This machine's TensorRT engine for the network of ``model``; a missing one is built first."""
        from cuvis_ai_rfdetr import trt_engine

        device = torch.device(model.model.device)
        if device.type != "cuda":
            raise RuntimeError("RFDETRSegmenter: backend='tensorrt' needs a CUDA device.")
        resolution = int(model.model.resolution)
        stream = getattr(self, "loaded_stream", None)
        name = trt_engine.engine_file_name(self.precision, resolution, device, stream=stream)
        path = trt_engine.find_engine(name, self.checkpoint_path, self.engine_dir, stream=stream)
        if path is None:
            path = self._build_engine(model, name, resolution)
        engine = trt_engine.TensorRTEngine(
            path, device, rebuild_hint=f"Rebuild it with: {self._build_command(resolution)} --force"
        )
        expected = (1, 3, resolution, resolution)
        if tuple(engine.input_shape) != expected:
            raise RuntimeError(
                f"RFDETRSegmenter: TensorRT engine {path} takes input "
                f"{tuple(engine.input_shape)}, the model needs {expected}; rebuild it."
            )
        return engine

    def _build_command(self, resolution: int) -> str:
        """The command that builds this node's engine by hand."""
        from cuvis_ai_rfdetr import trt_engine

        return trt_engine.build_command(
            self.checkpoint_path,
            self.variant,
            resolution,
            self.precision,
            checkpoint_loader=self.checkpoint_loader,
            engine_dir=self.engine_dir,
        )

    def _build_engine(self, model: Any, name: str, resolution: int) -> str:
        """Build the missing engine ``name`` from ``model``; one error naming the manual command if that fails."""
        from cuvis_ai_rfdetr import trt_engine

        command = self._build_command(resolution)
        if self.checkpoint_path is None or not os.path.isfile(self.checkpoint_path):
            where = self.engine_dir or trt_engine.default_engine_dir(self.checkpoint_path)
            raise FileNotFoundError(
                f"RFDETRSegmenter: no TensorRT engine {name} in {where}, and no checkpoint file "
                f"to build one from ({self.checkpoint_path}). Build it once with: {command}"
            )
        # cuvis-ai-core's build raises one error that names the command (failed build, no
        # writable folder, a lock held too long)
        return trt_engine.build_missing_engine(
            model,
            self.precision,
            name,
            checkpoint_path=self.checkpoint_path,
            engine_dir=self.engine_dir,
            variant=self.variant,
            stream=getattr(self, "loaded_stream", None),
            command=command,
        )

    def _apply_inference_options(self, model: Any) -> Any:
        """Export / cast / trace the network per ``precision`` and ``jit_trace``.

        No-op for the default (fp32, no trace): the network then runs exactly as
        trained. Uses rfdetr's ``model.inference`` (``optimize_for_inference``
        on releases that predate the rename) and returns what predicts afterwards:
        the predictor rfdetr 1.12 and later hand back, or ``model`` itself, which
        earlier releases change in place.
        """
        trace = self.jit_trace
        if trace and not hasattr(torch.jit, "trace"):
            logger.warning(
                f"RFDETRSegmenter {self.name!r}: torch {torch.__version__} has no "
                "torch.jit.trace; jit_trace has no effect and the network runs untraced."
            )
            trace = False
        if self.precision == "fp32" and not trace:
            return model
        optimize = getattr(model, "inference", None) or getattr(
            model, "optimize_for_inference", None
        )
        if optimize is None:
            raise RuntimeError(
                "RFDETRSegmenter: precision / jit_trace need rfdetr's model.inference() "
                "(or optimize_for_inference() on older releases); rfdetr>=1.8 is required."
            )
        options: dict[str, Any] = {
            "compile": trace,
            "batch_size": 1,
            "dtype": _PRECISION_DTYPES[self.precision],
        }
        if "compile_backend" in inspect.signature(optimize).parameters:
            # On CUDA, rfdetr 1.12 and later would replay a frozen CUDA graph by default.
            options["compile_backend"] = "torchscript"
        predictor = optimize(**options)
        return model if predictor is None else predictor

    def _build_model(self) -> Any:
        try:
            import rfdetr
        except ImportError as exc:
            raise ImportError(
                "RFDETRSegmenter requires the 'rfdetr' package at inference time. "
                "Install the Apache-2.0 tier with: pip install 'rfdetr>=1.8,<2'"
            ) from exc

        class_name = _SEG_VARIANT_CLASS_NAMES[self.variant]
        if self.checkpoint_loader == "pipeline":
            return self._build_from_pipeline(rfdetr, class_name)
        if self.checkpoint_path is not None and self.checkpoint_loader == "from_checkpoint":
            loader = getattr(rfdetr, "RFDETR", None)
            if loader is None or not hasattr(loader, "from_checkpoint"):
                raise RuntimeError(
                    "RFDETRSegmenter: checkpoint_loader='from_checkpoint' requires "
                    "rfdetr>=1.8 (rfdetr.RFDETR.from_checkpoint not found)."
                )
            loader_kwargs: dict[str, Any] = {}
            if self.resolution is not None:
                loader_kwargs["resolution"] = int(self.resolution)
            model = loader.from_checkpoint(str(self.checkpoint_path), **loader_kwargs)
            loaded = type(model).__name__
            if loaded != class_name:
                raise RuntimeError(
                    f"RFDETRSegmenter: checkpoint resolved to {loaded}, but "
                    f"variant={self.variant!r} expects {class_name}. Set variant to "
                    f"match the checkpoint or use checkpoint_loader='constructor'."
                )
            return model

        model_cls = getattr(rfdetr, class_name, None)
        if model_cls is None:
            raise RuntimeError(
                f"RFDETRSegmenter: the installed 'rfdetr' package does not export "
                f"{class_name}; rfdetr>=1.8 is required."
            )
        model_kwargs: dict[str, Any] = {}
        if self.checkpoint_path is not None:
            model_kwargs["pretrain_weights"] = str(self.checkpoint_path)
        if self.resolution is not None:
            model_kwargs["resolution"] = int(self.resolution)
        return model_cls(**model_kwargs)

    def _build_from_pipeline(self, rfdetr: Any, class_name: str) -> Any:
        """The trained network of an ``RFDETRTrainable`` node in a saved training pipeline."""
        from pathlib import Path

        import yaml

        weights_path = Path(str(self.checkpoint_path))
        config_path = weights_path.with_suffix(".yaml")
        if not config_path.exists():
            raise FileNotFoundError(
                f"RFDETRSegmenter: checkpoint_loader='pipeline' needs the pipeline yaml "
                f"next to {weights_path} ({config_path} not found)."
            )
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        node_config = next(
            (n for n in config.get("nodes", []) if n.get("name") == self.checkpoint_node), None
        )
        if node_config is None:
            raise ValueError(
                f"RFDETRSegmenter: no node named {self.checkpoint_node!r} in {config_path}."
            )
        hparams = node_config.get("hparams") or {}
        if not bool(hparams.get("segmentation", False)):
            raise ValueError(
                f"RFDETRSegmenter: node {self.checkpoint_node!r} in {config_path} was trained "
                "for detection (segmentation is false)."
            )
        trained_variant = str(hparams.get("variant", "medium")).lower()
        if trained_variant != self.variant:
            raise ValueError(
                f"RFDETRSegmenter: node {self.checkpoint_node!r} was trained as variant "
                f"{trained_variant!r}, this node is configured as {self.variant!r}."
            )
        if int(hparams.get("num_channels", 3)) != 3:
            raise ValueError("RFDETRSegmenter: the trained network does not take 3-channel images.")

        payload = torch.load(weights_path, map_location="cpu", weights_only=True)
        states = payload.get("state_dict", payload)
        state = states.get(self.checkpoint_node)
        if state is None:
            raise KeyError(
                f"RFDETRSegmenter: {weights_path} holds no weights for node {self.checkpoint_node!r}."
            )
        stream = self.checkpoint_stream
        if stream == "auto":
            candidates = [
                name
                for name, node_state in states.items()
                if name != self.checkpoint_node and "selected_stream" in node_state
            ]
            if len(candidates) > 1:
                raise ValueError(
                    f"RFDETRSegmenter: checkpoint_stream='auto' is ambiguous in {weights_path}: "
                    f"more than one node other than {self.checkpoint_node!r} carries a "
                    f"selected_stream ({candidates!r}). Set checkpoint_stream explicitly to "
                    "'regular' or 'ema'."
                )
            stream = "regular"
            if candidates:
                stream = "ema" if int(states[candidates[0]]["selected_stream"]) == 1 else "regular"
        prefix = "ema_model." if stream == "ema" else "model."
        weights = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        if not weights:
            raise KeyError(
                f"RFDETRSegmenter: node {self.checkpoint_node!r} in {weights_path} has no "
                f"{stream} weights ({prefix}*)."
            )

        model_kwargs: dict[str, Any] = {"pretrain_weights": None}
        resolution = self.resolution if self.resolution is not None else hparams.get("resolution")
        if resolution is not None:
            model_kwargs["resolution"] = int(resolution)
        class_names = hparams.get("class_names")
        if class_names:
            model_kwargs["num_classes"] = len(class_names)
        else:
            head_weight = weights.get("class_embed.weight")
            if head_weight is not None:
                # The head's output rows are num_classes + 1 (the background class);
                # class_names was never set at training time, so this is the only
                # record of how many classes the saved head was actually trained for.
                model_kwargs["num_classes"] = int(head_weight.shape[0]) - 1
        model = getattr(rfdetr, class_name)(**model_kwargs)
        model.model.model.load_state_dict(weights, strict=True)
        self.loaded_stream = stream
        return model

    def _extra_predict_kwargs(self, model: Any) -> dict[str, Any]:
        """``include_source_image=False`` when ``model.predict`` accepts it.

        The node never reads the source image rfdetr attaches to its
        predictions, so skipping it saves one frame copy per call without
        touching the predictions.
        """
        if self._predict_kwargs_for is not model:
            try:
                params = inspect.signature(model.predict).parameters
            except (TypeError, ValueError):
                params = {}
            self._predict_kwargs = (
                {"include_source_image": False} if "include_source_image" in params else {}
            )
            self._predict_kwargs_for = model
        return self._predict_kwargs

    def _predict_frame(self, model: Any, frame: Any) -> list[tuple]:
        """One HWC frame -> list of (x1, y1, x2, y2, conf, class_id, mask|None).

        ``frame`` is a uint8 NumPy array, or with ``gpu_input`` a ``[0, 1]``
        float tensor, which rfdetr takes channel-first.
        """
        if self.backend == "tensorrt":
            return self._predict_frame_trt(model, frame)
        if isinstance(frame, Tensor):
            frame = frame.permute(2, 0, 1).contiguous()
        result = model.predict(frame, threshold=self.threshold, **self._extra_predict_kwargs(model))
        if isinstance(result, (list, tuple)):
            result = result[0] if result else None
        if result is None:
            return []
        xyxy = getattr(result, "xyxy", None)
        if xyxy is None:
            return []
        confidence = getattr(result, "confidence", None)
        class_id = getattr(result, "class_id", None)
        inst_masks = getattr(result, "mask", None)  # supervision: [N, H, W] bool

        rows: list[tuple] = []
        for j in range(len(xyxy)):
            x1, y1, x2, y2 = (float(v) for v in xyxy[j])
            conf = float(confidence[j]) if confidence is not None else 0.0
            cid = int(class_id[j]) if class_id is not None else -1
            m = inst_masks[j] if inst_masks is not None else None
            rows.append((x1, y1, x2, y2, conf, cid, m))
        return rows

    def _predict_frame_trt(self, model: Any, frame: Any) -> list[tuple]:
        """One HWC frame through the TensorRT engine, with rfdetr's own pre- and post-processing.

        The steps of ``model.predict`` with the engine in place of the network:
        the frame in ``[0, 1]`` (a uint8 frame widened on the device and divided
        by a 255 tensor, as rfdetr does), bilinear resize without antialias to
        the model resolution, mean / std normalisation, the engine, rfdetr's
        post-processing with the node threshold, ``scores > threshold``. The
        instance masks stay on the device.
        """
        import torchvision.transforms.functional as tvf

        device = self._engine.device
        x = torch.as_tensor(frame).to(device)
        if x.dtype == torch.uint8:
            x = x.to(torch.float32) / torch.tensor(255.0, dtype=torch.float32, device=device)
        chw = x.permute(2, 0, 1).contiguous()
        height, width = int(chw.shape[1]), int(chw.shape[2])
        res = int(model.model.resolution)
        batch = tvf.resize(chw, [res, res], antialias=False)[None]
        out = self._engine(tvf.normalize(batch, model.means, model.stds))
        predictions = {
            "pred_boxes": out["dets"],
            "pred_logits": out["labels"],
            "pred_masks": out["masks"],
        }
        result = model.model.postprocess(
            predictions,
            target_sizes=torch.tensor([[height, width]], device=device),
            score_threshold=self.threshold,
        )[0]
        keep = result["scores"] > self.threshold
        boxes = result["boxes"][keep].float().cpu().tolist()
        scores = result["scores"][keep].float().cpu().tolist()
        labels = result["labels"][keep].cpu().tolist()
        masks = result["masks"][keep].squeeze(1) if "masks" in result else None
        return [
            (*boxes[j], scores[j], int(labels[j]), masks[j] if masks is not None else None)
            for j in range(len(scores))
        ]

    def forward(
        self,
        rgb_image: Tensor,
        context: Context | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        """Segment instances per frame; rasterize mask x confidence into a score map."""
        if rgb_image.dim() != 4 or rgb_image.shape[-1] != 3:
            raise ValueError(
                f"RFDETRSegmenter expects rgb_image of shape [B, H, W, 3], "
                f"got {tuple(rgb_image.shape)}."
            )
        model = self._ensure_model()
        batch, height, width = rgb_image.shape[0], rgb_image.shape[1], rgb_image.shape[2]
        device = rgb_image.device
        frames = to_unit_frames(rgb_image) if self.gpu_input else to_uint8_frames(rgb_image)

        # The fast paste builds the map on the input's device, the per-instance paste on the CPU.
        canvas_device = device if self.fast_paste else torch.device("cpu")
        scores = torch.zeros((batch, height, width, 1), dtype=torch.float32, device=canvas_device)
        anomaly_score = torch.zeros((batch,), dtype=torch.float32)
        detections: list[list[dict[str, Any]]] = []

        for idx in range(batch):
            frame = frames[idx]
            if self.tiling == "whole":
                tiles = [(0, frame)]
            else:
                tiles = [
                    (r0, frame[r0 : min(r0 + self.tile_rows, height)])
                    for r0 in self.row_starts
                    if min(r0 + self.tile_rows, height) > r0
                ]
            rows: list[tuple] = []
            for r0, tile in tiles:
                if self.jpeg_roundtrip:
                    tile = _jpeg_roundtrip(tile, self.jpeg_quality)
                kept = [
                    p
                    for p in self._predict_frame(model, tile)
                    if self.class_filter is None or p[5] == self.class_filter
                ]
                rows.extend(
                    (x1, y1 + r0, x2, y2 + r0, c, cid) for x1, y1, x2, y2, c, cid, _ in kept
                )
                self._paste_instances(scores[idx, :, :, 0], kept, r0)
            if self.tiling != "whole":
                rows = nms_rows(rows, self.nms_iou)

            items = [
                {"xyxy": [r[0], r[1], r[2], r[3]], "confidence": r[4], "class_id": r[5]}
                for r in rows
            ]
            detections.append(items)
            if self.score_reduction == "top_frac_mean":
                anomaly_score[idx] = top_frac_mean(scores[idx, :, :, 0], self.top_frac)
            else:
                anomaly_score[idx] = max((r[4] for r in rows), default=0.0)

        return {
            "scores": scores.to(device),
            "detections": detections,
            "anomaly_score": anomaly_score.to(device),
        }

    def _paste_instances(self, canvas: Tensor, preds: list[tuple], r0: int) -> None:
        """Max-paste one prediction's kept instances into the canvas (row offset ``r0``)."""
        if self.fast_paste:
            with_mask = [p for p in preds if p[6] is not None]
            max_paste_masks(canvas, [p[6] for p in with_mask], [p[4] for p in with_mask], r0)
            preds = [p for p in preds if p[6] is None]  # box fallback below
        for x1, y1, x2, y2, conf, _, m in preds:
            self._paste(canvas, m, conf, r0, x1, y1, x2, y2)

    @staticmethod
    def _paste(canvas: Tensor, inst_mask, conf: float, r0: int, x1, y1, x2, y2) -> None:
        """Max-paste one instance (mask if present, else its box) into the canvas."""
        h, w = canvas.shape
        if inst_mask is not None:
            m = torch.as_tensor(inst_mask, dtype=torch.bool, device=canvas.device)
            rows = min(m.shape[0], h - r0)
            if rows <= 0:
                return
            region = canvas[r0 : r0 + rows, : m.shape[1]]
            mm = m[:rows, : region.shape[1]]
            region[mm] = torch.maximum(region[mm], torch.tensor(conf))
            return
        col0 = min(max(int(math.floor(x1)), 0), w)
        col1 = min(max(int(math.ceil(x2)), 0), w)
        row0 = min(max(int(math.floor(y1)) + r0, 0), h)
        row1 = min(max(int(math.ceil(y2)) + r0, 0), h)
        if col1 > col0 and row1 > row0:
            canvas[row0:row1, col0:col1].clamp_(min=conf)
