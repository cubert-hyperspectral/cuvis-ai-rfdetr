"""Tests for RFDETRScoreMap: hand-built RF-DETR output dicts, no model.

Golden reference on tiled and untiled outputs, the stretch back from a square mask grid,
stream choice, filters and errors, the port contract, and the stage behaviour inside a
pipeline. Needs ``rfdetr`` (core tier) for its ``PostProcess``.
"""

from __future__ import annotations

import math

import pytest
import torch
from loguru import logger

pytest.importorskip("rfdetr")

from cuvis_ai_core.node.node import Node  # noqa: E402
from cuvis_ai_core.pipeline.pipeline import CuvisPipeline  # noqa: E402
from cuvis_ai_schemas.enums import ExecutionStage, NodeCategory, NodeTag  # noqa: E402
from cuvis_ai_schemas.pipeline import PortSpec  # noqa: E402

from cuvis_ai_rfdetr.node.rfdetr_score_map import RFDETRScoreMap  # noqa: E402

NEG = -10.0  # logit of a query/class pair that stays below every threshold


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def _conf(p: float) -> float:
    """The confidence PostProcess reports for a pair with logit ``_logit(p)``."""
    return float(torch.sigmoid(torch.tensor(_logit(p))))


QUERIES = 200  # RF-DETR-Seg medium's num_queries
RESOLUTION = 16  # a 4 x 4 mask grid at RF-DETR's mask stride of 4, no padding


def _node(**kwargs) -> RFDETRScoreMap:
    return RFDETRScoreMap(**{"resolution": RESOLUTION, **kwargs})


def _outputs(
    n: int, queries: int = QUERIES, classes: int = 3, grid: int = 4
) -> dict[str, torch.Tensor]:
    return {
        "pred_logits": torch.full((n, queries, classes), NEG),
        "pred_boxes": torch.full((n, queries, 4), 0.25),
        "pred_masks": torch.full((n, queries, grid, grid), -1.0),
    }


def _instance(out: dict, entry: int, query: int, label: int, p: float, rows, cols) -> None:
    out["pred_logits"][entry, query, label] = _logit(p)
    out["pred_masks"][entry, query, rows, cols] = 1.0


def _tiled_case() -> tuple[dict, torch.Tensor]:
    """One 7 x 4 frame as two 4-row tiles at rows 0 and 3 (4 x 4 mask grid = tile size)."""
    out = _outputs(2)
    _instance(out, 0, 0, 1, 0.9, slice(1, 4), slice(1, 2))  # frame rows 1-3, col 1
    _instance(out, 0, 2, 1, 0.4, slice(0, 1), slice(3, 4))  # below the threshold
    _instance(out, 1, 0, 1, 0.6, slice(0, 2), slice(0, 2))  # frame rows 3-4, cols 0-1
    _instance(out, 1, 1, 2, 0.8, slice(3, 4), slice(3, 4))  # class 2, frame row 6, col 3
    return out, torch.zeros(1, 7, 4, 3)


def test_golden_tiled_max_paste_with_class_filter() -> None:
    out, reference = _tiled_case()
    node = _node(threshold=0.5, class_filter=1, tile_rows=4, row_starts=[0, 3])
    scores = node(outputs=out, reference=reference)["scores"][0, :, :, 0]

    expected = torch.zeros(7, 4)
    expected[1:4, 1] = _conf(0.9)
    expected[3:5, 0:2] = torch.maximum(expected[3:5, 0:2], torch.tensor(_conf(0.6)))
    assert torch.allclose(scores, expected, atol=1e-6)
    assert scores[3, 1] == pytest.approx(_conf(0.9))  # overlap keeps the higher score


def test_same_map_when_postprocess_takes_no_threshold() -> None:
    """The node's own filter gives the same map when PostProcess gets no score_threshold.

    This runs the installed PostProcess with the keyword dropped; it does not run RF-DETR 1.8.
    """
    out, reference = _tiled_case()
    node = _node(class_filter=1, tile_rows=4, row_starts=[0, 3])
    expected = node(outputs=out, reference=reference)["scores"]
    node._postprocess_kwargs = {}
    assert torch.equal(node(outputs=out, reference=reference)["scores"], expected)


def test_without_class_filter_every_class_is_pasted() -> None:
    out, reference = _tiled_case()
    node = _node(tile_rows=4, row_starts=[0, 3])
    scores = node(outputs=out, reference=reference)["scores"][0, :, :, 0]
    assert scores[6, 3] == pytest.approx(_conf(0.8))
    assert scores[0, 3] == 0.0  # 0.4 stays below the threshold


def test_threshold_is_strict() -> None:
    out, reference = _tiled_case()
    node = _node(threshold=_conf(0.9), tile_rows=4, row_starts=[0, 3])
    assert node(outputs=out, reference=reference)["scores"].max() == 0.0


def test_masks_are_stretched_back_from_a_square_grid() -> None:
    """An 8 x 4 frame resized to a square model input: the 4 x 4 grid maps back to 8 x 4."""
    out = _outputs(1)
    _instance(out, 0, 0, 1, 0.9, slice(None), slice(0, 2))
    scores = _node()(outputs=out, reference=torch.zeros(1, 8, 4, 3))["scores"]

    expected = torch.zeros(1, 8, 4, 1)
    expected[0, :, 0:2, 0] = _conf(0.9)
    assert torch.allclose(scores, expected, atol=1e-6)


def test_padded_grid_is_cropped_before_the_resize() -> None:
    """Seg medium at 640 with native transforms: input padded to 648 (block 24), grid 162.

    Only the top-left 160 x 160 of the grid covers the image. A mask on the top half of that
    part lands on the top half of a 400-row tile (stretching the whole grid would end it at
    row 197); a mask on the padding alone lands nowhere (stretched: the last 5 rows).
    """
    out = _outputs(1, grid=162)
    _instance(out, 0, 0, 1, 0.9, slice(0, 80), slice(0, 160))
    _instance(out, 0, 1, 1, 0.8, slice(160, 162), slice(None))
    node = RFDETRScoreMap(resolution=640)
    scores = node(outputs=out, reference=torch.zeros(1, 400, 40, 3))["scores"][0, :, :, 0]
    expected = torch.zeros(400, 40)
    expected[:200] = _conf(0.9)
    assert torch.allclose(scores, expected, atol=1e-6)
    assert node.hparams["resolution"] == 640


def test_unpadded_grid_at_640_is_not_cropped() -> None:
    """The training node's own resize (native_transforms off) gives a 160 x 160 grid at 640."""
    out = _outputs(1, grid=160)
    _instance(out, 0, 0, 1, 0.9, slice(0, 80), slice(None))
    scores = RFDETRScoreMap(resolution=640)(outputs=out, reference=torch.zeros(1, 40, 40, 3))
    expected = torch.zeros(40, 40)
    expected[:20] = _conf(0.9)
    assert torch.allclose(scores["scores"][0, :, :, 0], expected, atol=1e-6)


def test_frames_of_a_batch_stay_apart() -> None:
    out = _outputs(2)
    _instance(out, 1, 0, 1, 0.7, slice(0, 1), slice(0, 1))
    scores = _node()(outputs=out, reference=torch.zeros(2, 4, 4, 3))["scores"]
    assert scores[0].max() == 0.0
    assert scores[1, 0, 0, 0] == pytest.approx(_conf(0.7))


@pytest.mark.parametrize(
    ("stream", "with_ema", "expected_p"),
    [("auto", True, 0.8), ("auto", False, 0.6), ("regular", True, 0.6), ("ema", True, 0.8)],
)
def test_stream_choice(stream: str, with_ema: bool, expected_p: float) -> None:
    regular, ema = _outputs(1), _outputs(1)
    _instance(regular, 0, 0, 1, 0.6, slice(0, 1), slice(0, 1))
    _instance(ema, 0, 0, 1, 0.8, slice(0, 1), slice(0, 1))
    node = _node(stream=stream)
    scores = node(
        outputs=regular, ema_outputs=ema if with_ema else None, reference=torch.zeros(1, 4, 4, 3)
    )["scores"]
    assert scores[0, 0, 0, 0] == pytest.approx(_conf(expected_p))


def test_ema_stream_without_ema_outputs_falls_back_and_warns_once() -> None:
    regular = _outputs(1)
    _instance(regular, 0, 0, 1, 0.6, slice(0, 1), slice(0, 1))
    node = _node(stream="ema")
    messages: list[str] = []
    sink = logger.add(messages.append, level="WARNING")
    try:
        for _ in range(2):
            scores = node(outputs=regular, reference=torch.zeros(1, 4, 4, 3))["scores"]
            assert scores[0, 0, 0, 0] == pytest.approx(_conf(0.6))
    finally:
        logger.remove(sink)
    assert len(messages) == 1
    assert "no ema_outputs" in messages[0]


def test_auto_stream_logs_once_when_it_moves_to_ema() -> None:
    regular, ema = _outputs(1), _outputs(1)
    _instance(regular, 0, 0, 1, 0.6, slice(0, 1), slice(0, 1))
    _instance(ema, 0, 0, 1, 0.8, slice(0, 1), slice(0, 1))
    node = _node(stream="auto")
    reference = torch.zeros(1, 4, 4, 3)
    messages: list[str] = []
    sink = logger.add(messages.append, level="INFO")
    try:
        node(outputs=regular, reference=reference)
        assert messages == []
        for _ in range(2):
            scores = node(outputs=regular, ema_outputs=ema, reference=reference)["scores"]
            assert scores[0, 0, 0, 0] == pytest.approx(_conf(0.8))
    finally:
        logger.remove(sink)
    assert len(messages) == 1
    assert "switches from the live outputs to the EMA outputs" in messages[0]


def test_auto_stream_with_ema_from_the_start_logs_nothing() -> None:
    node = _node(stream="auto")
    messages: list[str] = []
    sink = logger.add(messages.append, level="INFO")
    try:
        node(outputs=_outputs(1), ema_outputs=_outputs(1), reference=torch.zeros(1, 4, 4, 3))
    finally:
        logger.remove(sink)
    assert messages == []


@pytest.mark.parametrize(
    ("node_kwargs", "out", "reference", "match"),
    [
        ({}, _outputs(3), torch.zeros(1, 4, 4, 3), "expected 1 frames x 1 tiles"),
        (
            {"tile_rows": 4, "row_starts": [0, 3]},
            _outputs(2),
            torch.zeros(1, 6, 4, 3),
            "do not fit",
        ),
        (
            {},
            {"pred_logits": torch.zeros(1, 3, 3), "pred_boxes": torch.zeros(1, 3, 4)},
            torch.zeros(1, 4, 4, 3),
            "no pred_masks",
        ),
        (
            {},
            {**_outputs(1), "pred_masks": torch.zeros(1, QUERIES, 4, 6)},
            torch.zeros(1, 4, 6, 3),
            "not square",
        ),
        ({}, _outputs(1, queries=QUERIES * 13), torch.zeros(1, 4, 4, 3), "queries"),
        (
            {},
            {**_outputs(1), "pred_masks": {"sparse": torch.zeros(1)}},
            torch.zeros(1, 4, 4, 3),
            "not a dense mask grid",
        ),
        ({"variant": "nano"}, _outputs(1), torch.zeros(1, 4, 4, 3), "queries"),
        ({"resolution": 432}, _outputs(1), torch.zeros(1, 4, 4, 3), "does not fit resolution"),
    ],
)
def test_forward_errors(node_kwargs: dict, out: dict, reference: torch.Tensor, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _node(**node_kwargs)(outputs=out, reference=reference)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"variant": "tiny"}, "variant"),
        ({"threshold": 1.5}, "threshold"),
        ({"stream": "best"}, "stream"),
        ({"tile_rows": 405}, "both"),
        ({"tile_rows": 0, "row_starts": [0]}, "tile_rows must be"),
        ({"tile_rows": 4, "row_starts": []}, "tile_rows must be"),
        ({"resolution": 0}, "resolution"),
    ],
)
def test_constructor_rejects_bad_arguments(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _node(**kwargs)


def test_port_contract_and_hparams() -> None:
    node = _node(variant="Medium", class_filter=1, tile_rows=4, row_starts=[0, 3])
    out, reference = _tiled_case()
    scores = node(outputs=out, reference=reference)["scores"]
    spec = RFDETRScoreMap.OUTPUT_SPECS["scores"]
    assert scores.dtype == spec.dtype
    assert scores.shape == (1, 7, 4, 1)
    assert not scores.requires_grad
    assert RFDETRScoreMap.INPUT_SPECS["ema_outputs"].optional
    assert node.hparams["variant"] == "medium"
    assert node.hparams["row_starts"] == [0, 3]
    assert node.postprocess.num_select == 200  # RF-DETR-Seg medium's model config
    assert node.hparams["resolution"] == RESOLUTION
    assert RFDETRScoreMap()._model_resolution == 432  # None: the variant's default


def test_stages_and_not_exportable() -> None:
    assert RFDETRScoreMap.EXECUTION_STAGES == {
        ExecutionStage.VAL,
        ExecutionStage.TEST,
        ExecutionStage.INFERENCE,
    }
    assert NodeTag.ONNX not in RFDETRScoreMap._tags  # PostProcess selects by value


# ---------------------------------------------------------------- stage integration
class _FakeTrainable(Node):
    """Stands in for RFDETRTrainable: the batch image in, a fixed raw outputs dict out."""

    _category = NodeCategory.MODEL
    _tags = frozenset({NodeTag.SEGMENTATION})
    INPUT_SPECS = {"rgb_image": PortSpec(dtype=torch.float32, shape=(-1, -1, -1, -1))}
    OUTPUT_SPECS = {
        "outputs": PortSpec(dtype=dict, shape=()),
        "image": PortSpec(dtype=torch.float32, shape=(-1, -1, -1, -1)),
    }

    def forward(self, rgb_image: torch.Tensor, **_) -> dict:
        out = _outputs(rgb_image.shape[0])
        _instance(out, 0, 0, 1, 0.9, slice(0, 2), slice(0, 2))
        return {"outputs": out, "image": rgb_image}


class _FakeTrainableBeforeEma(_FakeTrainable):
    """Declares ema_outputs like RFDETRTrainable, but sends none (no EMA update yet)."""

    OUTPUT_SPECS = {
        **_FakeTrainable.OUTPUT_SPECS,
        "ema_outputs": PortSpec(dtype=dict, shape=(), optional=True),
    }


def test_ema_stream_runs_at_val_before_the_first_ema_update() -> None:
    pipe = CuvisPipeline("score_map_sanity_val")
    model = _FakeTrainableBeforeEma(name="model")
    score_map = _node(name="score_map", stream="ema")
    pipe.connect(model.outputs.outputs, score_map.inputs.outputs)
    pipe.connect(model.outputs.ema_outputs, score_map.inputs.ema_outputs)
    pipe.connect(model.outputs.image, score_map.inputs.reference)

    out = pipe.forward(batch={"rgb_image": torch.zeros(1, 4, 4, 3)}, stage=ExecutionStage.VAL)
    assert out[("score_map", "scores")][0, 0, 0, 0] == pytest.approx(_conf(0.9))


def test_runs_at_val_test_inference_and_skips_train() -> None:
    pipe = CuvisPipeline("score_map_stages")
    model, score_map = _FakeTrainable(name="model"), _node(name="score_map")
    pipe.connect(model.outputs.outputs, score_map.inputs.outputs)
    pipe.connect(model.outputs.image, score_map.inputs.reference)
    batch = {"rgb_image": torch.zeros(1, 4, 4, 3)}

    assert ("score_map", "scores") not in pipe.forward(batch=batch, stage=ExecutionStage.TRAIN)
    for stage in (ExecutionStage.VAL, ExecutionStage.TEST, ExecutionStage.INFERENCE):
        scores = pipe.forward(batch=batch, stage=stage)[("score_map", "scores")]
        assert scores.shape == (1, 4, 4, 1)
        assert scores[0, 0, 0, 0] == pytest.approx(_conf(0.9))


def _trainable_image_spec() -> PortSpec:
    from cuvis_ai_rfdetr.node.rfdetr_trainable import RFDETRTrainable

    return RFDETRTrainable.INPUT_SPECS["rgb_image"]


class _ImageSource(Node):
    """Passes the batch image on, with the spec of RFDETRTrainable's rgb_image input."""

    _category = NodeCategory.TRANSFORM
    _tags = frozenset({NodeTag.TORCH})
    INPUT_SPECS = {"image": _trainable_image_spec()}
    OUTPUT_SPECS = {"image": _trainable_image_spec()}

    def forward(self, image: torch.Tensor, **_) -> dict:
        return {"image": image}


class _SpecTrainable(_FakeTrainable):
    """Takes its image through RFDETRTrainable's own rgb_image spec."""

    INPUT_SPECS = {"rgb_image": _trainable_image_spec()}


def test_reference_takes_the_image_wired_to_the_trainable() -> None:
    """The README wiring: one image feeds the training node's rgb_image and the reference."""
    assert RFDETRScoreMap.INPUT_SPECS["reference"].dtype == _trainable_image_spec().dtype
    pipe = CuvisPipeline("score_map_reference_wiring")
    source = _ImageSource(name="source")
    model, score_map = _SpecTrainable(name="model"), _node(name="score_map")
    pipe.connect(source.outputs.image, model.inputs.rgb_image)
    pipe.connect(source.outputs.image, score_map.inputs.reference)
    pipe.connect(model.outputs.outputs, score_map.inputs.outputs)

    out = pipe.forward(batch={"image": torch.zeros(1, 4, 4, 3)}, stage=ExecutionStage.VAL)
    scores = out[("score_map", "scores")]
    assert scores.shape == (1, 4, 4, 1)
    assert scores[0, 0, 0, 0] == pytest.approx(_conf(0.9))


# ---------------------------------------------------------------- training node mode
class _ModeRecorder(torch.nn.Module):
    """Stands in for the LW-DETR model: records the mode it ran in."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[bool] = []

    def forward(self, samples, targets=None):
        self.seen.append(self.training)
        return {"pred_logits": torch.zeros(1)}


def _bare_trainable():
    from cuvis_ai_rfdetr.node.rfdetr_trainable import RFDETRTrainable

    node = RFDETRTrainable.__new__(RFDETRTrainable)
    torch.nn.Module.__init__(node)
    node.model = _ModeRecorder()
    node.ema_model = None
    node.num_channels = 3
    node.eval_tile_rows = None
    node.native_transforms = False
    node._resized_samples = lambda rgb_image, targets_mask, stage: (rgb_image, [])
    node._epoch_end_ema_update = lambda context: None
    return node


@pytest.mark.parametrize(
    "stage", [ExecutionStage.VAL, ExecutionStage.TEST, ExecutionStage.INFERENCE]
)
def test_trainable_runs_the_live_model_in_eval_outside_train(stage: ExecutionStage) -> None:
    """A loader that never calls .eval() leaves the node in train mode; the model still evals."""
    from cuvis_ai_schemas.execution import Context

    node = _bare_trainable()
    node.train()
    node.forward(rgb_image=torch.zeros(1, 4, 4, 3), context=Context(stage=stage))
    assert node.model.seen == [False]
    assert node.model.training  # mode restored afterwards


def test_trainable_keeps_the_live_model_in_train_mode_at_train() -> None:
    from cuvis_ai_schemas.execution import Context

    node = _bare_trainable()
    node.train()
    node.forward(
        rgb_image=torch.zeros(1, 4, 4, 3),
        targets_mask=torch.zeros(1, 4, 4, dtype=torch.int32),
        context=Context(stage=ExecutionStage.TRAIN),
    )
    assert node.model.seen == [True]


class _MasksOnRequest(_ModeRecorder):
    """rfdetr 1.12 and later: an eval-mode model gives the auxiliary masks only on request."""

    def forward(self, samples, targets=None, *, all_layer_masks: bool = False):
        self.all_layer_masks = all_layer_masks
        return super().forward(samples, targets)


@pytest.mark.parametrize(
    ("stage", "segmentation", "with_targets", "expected"),
    [
        (ExecutionStage.VAL, True, True, True),
        (ExecutionStage.TEST, True, True, True),
        (ExecutionStage.INFERENCE, True, True, False),  # no loss runs at INFERENCE
        (ExecutionStage.VAL, True, False, False),
        (ExecutionStage.VAL, False, True, False),  # a detection model has no masks
    ],
)
def test_trainable_asks_for_the_masks_the_loss_reads(
    stage: ExecutionStage, segmentation: bool, with_targets: bool, expected: bool
) -> None:
    from cuvis_ai_schemas.execution import Context

    node = _bare_trainable()
    node.model = _MasksOnRequest()
    node.segmentation = segmentation
    targets = [{"labels": torch.zeros(0)}] if with_targets else []
    node._resized_samples = lambda rgb_image, targets_mask, stage: (rgb_image, targets)
    node.forward(rgb_image=torch.zeros(1, 4, 4, 3), context=Context(stage=stage))
    assert node.model.all_layer_masks is expected
