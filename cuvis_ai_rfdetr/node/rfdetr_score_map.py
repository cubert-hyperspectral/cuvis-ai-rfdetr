"""Score map of a training graph's RF-DETR segmentation outputs, for display and evaluation."""

from __future__ import annotations

import inspect
from typing import Any

import torch
from cuvis_ai_core.node.node import Node
from cuvis_ai_schemas.enums import ExecutionStage, NodeCategory, NodeTag
from cuvis_ai_schemas.pipeline import PortSpec
from loguru import logger
from torch import Tensor

from cuvis_ai_rfdetr._compat import base_kwargs
from cuvis_ai_rfdetr.functional import max_paste_masks
from cuvis_ai_rfdetr.node.rfdetr_trainable import _SEG_CLASS_NAMES

_DISPLAY_STAGES = {ExecutionStage.VAL, ExecutionStage.TEST, ExecutionStage.INFERENCE}
_STREAMS = ("auto", "regular", "ema")


def _postprocess_cls() -> Any:
    """RF-DETR's ``PostProcess`` (``rfdetr.models.postprocess``, from 1.8.0 on)."""
    from rfdetr.models.postprocess import PostProcess

    return PostProcess


class RFDETRScoreMap(Node):
    """Score map ``[B, H, W, 1]`` from the raw outputs of :class:`RFDETRTrainable`.

    Lets a training graph show what its RF-DETR segmentation model finds, with the weights it
    is training: wire the training node's ``outputs`` (and ``ema_outputs``) here, and the
    training node's input image as ``reference``. Each kept instance's mask times its
    confidence is max-pasted into a map of the reference's height and width, the meaning of
    :class:`RFDETRSegmenter`'s ``scores``. The outputs go through RF-DETR's own
    ``PostProcess`` (top ``num_select`` of the variant's model config), as in
    ``model.predict`` and :class:`RFDETRMapMetric`; an instance is kept when its confidence
    is above ``threshold`` and, with ``class_filter`` set, its class matches. On rfdetr 1.8,
    PostProcess resizes all ``num_select`` masks of each tile before the threshold applies,
    so memory grows with ``num_select`` and the tile size.

    Geometry: masks are resized to each model input's own frame size, which inverts a plain
    resize of that frame to the model resolution. This is what RF-DETR's val transform does
    for its models (``square_resize_div_64``) and what the training node's own resize does.
    With ``native_transforms`` the training node pads the batch to a multiple of the
    backbone's block (``patch_size * num_windows``); when ``resolution`` is not such a
    multiple (seg medium at 640 pads to 648), the padded rows and columns of the mask grid
    are cropped before the resize, so the map lines up for both settings. The crop is a whole
    number of mask cells: a padded ``resolution`` that is no multiple of the mask stride (4)
    shifts the map by up to half a cell. ``resolution``
    must be the training node's; a mask grid that fits neither the padded nor the unpadded
    size raises. With ``tile_rows`` and
    ``row_starts`` set to the training node's ``eval_tile_rows`` and ``eval_row_starts``,
    the outputs hold one row tile per entry (all tiles of frame 0, then frame 1, ...), and
    each tile's masks are pasted at its row offset; overlapping tiles keep the higher score.
    Mask grids that are not square mean the input was resized keeping its aspect ratio and
    padded, which this node cannot map back; it raises then.

    The node sees only the outputs, not the training node's settings. It checks the number
    of model inputs against frames x tiles, the number of queries against the variant's
    ``num_queries`` (a different count means another variant, a model run in train mode
    with its extra query groups, or a checkpoint that sets its own ``num_queries``) and the
    mask grid against ``resolution``. ``num_select`` also comes from the variant's defaults,
    so a checkpoint with another ``num_select`` keeps the default top-k without an error. It cannot tell
    whether ``row_starts`` match the training node: other offsets paste tiles at the wrong
    rows without an error. Copy them from the training node (``eval_row_starts``).

    ``stream`` picks the weights: ``"auto"`` (default) the EMA outputs when the training node
    sends them, else the regular ones; ``"regular"`` the live model's ``outputs``; ``"ema"``
    the weight average's ``ema_outputs``. The training node sends no EMA outputs before its
    first EMA update (Lightning's sanity validation before the first step, for example);
    ``"ema"`` then falls back to ``outputs`` and logs one warning; ``"auto"`` logs one info
    line when it first moves from the live to the EMA outputs. Unlike
    :class:`RFDETRSegmenter`'s ``checkpoint_stream``, ``"auto"`` does not read the stream an
    :class:`RFDETRMapMetric` recorded as best.

    Runs at VAL, TEST and INFERENCE (the training node sends tiled, full-frame outputs only
    there) and has no connection to the loss, so the training is unchanged. Display only: no
    gradient, and not exportable (``PostProcess`` selects detections by value).
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {NodeTag.SEGMENTATION, NodeTag.POSTPROCESSING, NodeTag.ANOMALY, NodeTag.TORCH}
    )
    # Declared on the class (cuvis-ai-core >= 0.15); older cores take it via base_kwargs.
    EXECUTION_STAGES = frozenset(_DISPLAY_STAGES)

    INPUT_SPECS = {
        "outputs": PortSpec(
            dtype=dict,
            shape=(),
            description="Raw RF-DETR outputs of the live weights (RFDETRTrainable.outputs), "
            "with pred_masks.",
        ),
        "ema_outputs": PortSpec(
            dtype=dict,
            shape=(),
            optional=True,
            description="Raw RF-DETR outputs of the EMA weights (RFDETRTrainable.ema_outputs).",
        ),
        "reference": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, -1),
            description="The training node's input image [B, H, W, C]; only its batch size, "
            "height and width are read.",
        ),
    }
    OUTPUT_SPECS = {
        "scores": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, 1),
            description="Per-pixel instance-mask score map [B, H, W, 1]: "
            "max(mask_i * confidence_i) over kept instances, background 0.",
        ),
    }

    def __init__(
        self,
        variant: str = "medium",
        threshold: float = 0.5,
        class_filter: int | None = None,
        stream: str = "auto",
        tile_rows: int | None = None,
        row_starts: list[int] | None = None,
        resolution: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Configure the map.

        Parameters
        ----------
        variant : str
            The training node's segmentation variant (``"nano"`` ... ``"2xlarge"``); it sets
            ``num_select``, ``num_queries`` and the block size from RF-DETR's model config.
        threshold : float
            Keep instances whose confidence is above this value, in ``[0, 1]``.
        class_filter : int, optional
            Keep only instances of this model class id; ``None`` keeps every class.
        stream : str
            ``"auto"`` (EMA outputs when present), ``"regular"`` or ``"ema"`` (EMA outputs,
            the regular ones with a warning while there are none).
        tile_rows : int, optional
            The training node's ``eval_tile_rows``; set together with ``row_starts``.
        row_starts : list of int, optional
            The training node's ``eval_row_starts``; a mismatch is not detected.
        resolution : int, optional
            The training node's ``resolution``; ``None`` takes the variant's default, as the
            training node does.
        """
        variant_key = str(variant).lower()
        if variant_key not in _SEG_CLASS_NAMES:
            raise ValueError(
                f"RFDETRScoreMap: variant must be one of {sorted(_SEG_CLASS_NAMES)}, "
                f"got {variant!r}."
            )
        threshold = float(threshold)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"RFDETRScoreMap: threshold must be within [0, 1], got {threshold}.")
        if class_filter is not None:
            class_filter = int(class_filter)
        stream = str(stream).lower()
        if stream not in _STREAMS:
            raise ValueError(f"RFDETRScoreMap: stream must be one of {_STREAMS}, got {stream!r}.")
        if (tile_rows is None) != (row_starts is None):
            raise ValueError("RFDETRScoreMap: set both tile_rows and row_starts, or neither.")
        if tile_rows is not None:
            tile_rows = int(tile_rows)
            row_starts = [int(s) for s in row_starts]
            if tile_rows <= 0 or not row_starts or min(row_starts) < 0:
                raise ValueError(
                    "RFDETRScoreMap: tile_rows must be > 0 and row_starts a non-empty list of "
                    "row offsets >= 0."
                )
        if resolution is not None:
            resolution = int(resolution)
            if resolution <= 0:
                raise ValueError(f"RFDETRScoreMap: resolution must be > 0, got {resolution}.")

        self.variant = variant_key
        self.threshold = threshold
        self.class_filter = class_filter
        self.stream = stream
        self.tile_rows = tile_rows
        self.row_starts = row_starts
        self.resolution = resolution

        super().__init__(
            **base_kwargs(kwargs, execution_stages=_DISPLAY_STAGES),
            variant=self.variant,
            threshold=self.threshold,
            class_filter=self.class_filter,
            stream=self.stream,
            tile_rows=self.tile_rows,
            row_starts=self.row_starts,
            resolution=self.resolution,
            **kwargs,
        )

        try:
            import rfdetr.config as rfdetr_config
        except ImportError as exc:  # pragma: no cover - environment-dependent
            raise ImportError(
                "RFDETRScoreMap requires the 'rfdetr' package: pip install 'rfdetr>=1.8,<2'"
            ) from exc
        config = getattr(rfdetr_config, f"{_SEG_CLASS_NAMES[variant_key]}Config")()
        postprocess_cls = _postprocess_cls()
        self.postprocess = postprocess_cls(num_select=int(config.num_select))
        self._num_queries = int(config.num_queries)
        self._model_resolution = int(resolution if resolution is not None else config.resolution)
        self._block = int(config.patch_size) * int(config.num_windows)
        self._mask_ratio = int(getattr(config, "mask_downsample_ratio", 4))
        self._warned_missing_ema = False
        # None, then "live" once "auto" showed the live outputs, then "switched" after the one
        # info log when it moves to the EMA outputs.
        self._auto_state: str | None = None
        # RF-DETR 1.9 drops detections at or below a given threshold before it upsamples their
        # masks; the kept rows are the same, so pass it where the installed PostProcess takes it.
        self._postprocess_kwargs: dict[str, Any] = (
            {"score_threshold": self.threshold}
            if "score_threshold" in inspect.signature(postprocess_cls.forward).parameters
            else {}
        )

    def forward(
        self,
        outputs: dict,
        reference: Tensor,
        ema_outputs: dict | None = None,
        **_: Any,
    ) -> dict[str, Tensor]:
        """Max-paste the kept instances' mask x confidence into a ``[B, H, W, 1]`` map."""
        raw = self._select_stream(outputs, ema_outputs)
        masks = raw.get("pred_masks")
        if masks is None:
            raise ValueError(
                "RFDETRScoreMap: the outputs carry no pred_masks; it needs a segmentation model "
                "(RFDETRTrainable with segmentation=True)."
            )
        queries = int(raw["pred_logits"].shape[1])
        if queries != self._num_queries:
            raise ValueError(
                f"RFDETRScoreMap: the outputs hold {queries} queries, the {self.variant} variant "
                f"has {self._num_queries}; set variant to the training node's, and run the "
                "model in eval mode (train mode adds extra query groups). A training node that "
                "takes its model config from a checkpoint may also set another num_queries, "
                "which this node does not support yet."
            )
        if not torch.is_tensor(masks):
            raise ValueError(
                "RFDETRScoreMap: pred_masks is not a dense mask grid; RF-DETR's mask head runs "
                "sparse in train mode, so run the model in eval mode."
            )
        if masks.shape[-2] != masks.shape[-1]:
            raise ValueError(
                f"RFDETRScoreMap: the mask grid {tuple(masks.shape[-2:])} is not square, so the "
                "model input was resized keeping its aspect ratio and padded; the masks cannot "
                "be mapped back to the frame."
            )
        valid = self._valid_grid(int(masks.shape[-1]))
        if valid != int(masks.shape[-1]):
            raw = {**raw, "pred_masks": masks[..., :valid, :valid]}

        batch, height, width = (int(s) for s in reference.shape[:3])
        offsets = self.row_starts if self.tile_rows is not None else [0]
        tile_height = self.tile_rows if self.tile_rows is not None else height
        if max(offsets) + tile_height > height:
            raise ValueError(
                f"RFDETRScoreMap: tiles of {tile_height} rows at {offsets} do not fit a frame of "
                f"{height} rows."
            )
        if int(masks.shape[0]) != batch * len(offsets):
            raise ValueError(
                f"RFDETRScoreMap: the outputs hold {int(masks.shape[0])} model inputs, expected "
                f"{batch} frames x {len(offsets)} tiles; set tile_rows / row_starts to the "
                "training node's eval_tile_rows / eval_row_starts."
            )

        sizes = torch.tensor([[tile_height, width]] * int(masks.shape[0]), device=masks.device)
        scores = torch.zeros(
            (batch, height, width, 1), dtype=torch.float32, device=reference.device
        )
        with torch.no_grad():
            results = self.postprocess(raw, sizes, **self._postprocess_kwargs)
            for index, result in enumerate(results):
                keep = result["scores"] > self.threshold
                if self.class_filter is not None:
                    keep = keep & (result["labels"] == self.class_filter)
                frame, tile = divmod(index, len(offsets))
                max_paste_masks(
                    scores[frame, :, :, 0],
                    result["masks"][keep].squeeze(1),
                    result["scores"][keep],
                    row_offset=offsets[tile],
                )
        return {"scores": scores}

    def _valid_grid(self, grid: int) -> int:
        """Side of the mask grid that covers the image: the whole grid, or the unpadded part."""
        resolution, ratio = self._model_resolution, self._mask_ratio
        padded = -(-resolution // self._block) * self._block
        if grid == resolution // ratio:
            return grid
        if grid == padded // ratio:
            return round(resolution / ratio)
        raise ValueError(
            f"RFDETRScoreMap: a {grid} x {grid} mask grid does not fit resolution {resolution} "
            f"(expected {resolution // ratio}, or {padded // ratio} when padded); set resolution "
            "to the training node's."
        )

    def _select_stream(self, outputs: dict, ema_outputs: dict | None) -> dict:
        if self.stream == "regular":
            return outputs
        if ema_outputs is not None:
            if self._auto_state == "live":
                logger.info(
                    "RFDETRScoreMap: stream='auto' switches from the live outputs to the EMA "
                    "outputs, now that the training node sends them; the map can jump here."
                )
                self._auto_state = "switched"
            return ema_outputs
        if self.stream == "auto" and self._auto_state is None:
            self._auto_state = "live"
        if self.stream == "ema" and not self._warned_missing_ema:
            logger.warning(
                "RFDETRScoreMap: stream='ema' but no ema_outputs arrived (no EMA update yet, or "
                "the training node has no ema_decay); showing the regular outputs until they do."
            )
            self._warned_missing_ema = True
        return outputs
