"""RFDETRCriterionLoss runs its criterion in eval mode outside TRAIN.

A loader that never calls ``.eval()`` leaves every node in train mode. The training node
still runs its model in eval mode at VAL and TEST (200 queries for the medium variant), so
the loss node must match with the eval-mode criterion too: in train mode RF-DETR's
criterion matches 13 query groups, so 1.9 refuses 200 queries and 1.8 returns another
loss. Uses a real ``SetCriterion``
built from RF-DETR's configs, without pretrained weights; the model outputs are synthetic.
"""

from __future__ import annotations

import math

import pytest
import torch

rfdetr = pytest.importorskip("rfdetr")
pytest.importorskip("rfdetr.models.lwdetr")

from cuvis_ai_core.node.node import Node  # noqa: E402
from cuvis_ai_core.pipeline.pipeline import CuvisPipeline  # noqa: E402
from cuvis_ai_schemas.enums import ExecutionStage, NodeCategory, NodeTag  # noqa: E402
from cuvis_ai_schemas.execution import Context  # noqa: E402
from cuvis_ai_schemas.pipeline import PortSpec  # noqa: E402

from cuvis_ai_rfdetr.node.rfdetr_loss import RFDETRCriterionLoss  # noqa: E402

QUERIES = 200  # medium segmentation variant
GROUPS = 13  # group_detr of RF-DETR's training config


class _ConfigOnlyWrapper:
    """Stands in for rfdetr.RFDETRSegMedium: the configs, no weights download."""

    def __init__(self, **kwargs) -> None:
        from rfdetr.config import RFDETRSegMediumConfig

        self.model_config = RFDETRSegMediumConfig(**kwargs)

    def get_train_config(self, **kwargs):
        from rfdetr.config import SegmentationTrainConfig

        return SegmentationTrainConfig(**kwargs)


@pytest.fixture
def loss_node(monkeypatch) -> RFDETRCriterionLoss:
    monkeypatch.setattr(rfdetr, "RFDETRSegMedium", _ConfigOnlyWrapper)
    node = RFDETRCriterionLoss(
        name="loss", dataset_dir=".", variant="medium", segmentation=True, class_names=["a", "b"]
    )
    assert node.criterion.group_detr == GROUPS
    return node


def _head(gen: torch.Generator, queries: int) -> dict:
    return {
        "pred_logits": torch.randn(1, queries, 3, generator=gen),
        "pred_boxes": torch.rand(1, queries, 4, generator=gen) * 0.5 + 0.25,
        "pred_masks": torch.randn(1, queries, 8, 8, generator=gen),
    }


def _outputs(queries: int) -> dict:
    gen = torch.Generator().manual_seed(queries)
    out = _head(gen, queries)
    out["aux_outputs"] = [_head(gen, queries) for _ in range(3)]
    out["enc_outputs"] = _head(gen, queries)
    return out


def _targets() -> list[dict]:
    masks = torch.zeros(1, 32, 32, dtype=torch.bool)
    masks[0, 10:20, 10:20] = True
    return [
        {"labels": torch.tensor([1]), "boxes": torch.tensor([[0.5, 0.5, 0.3, 0.3]]), "masks": masks}
    ]


class _FakeTrainable(Node):
    """Emits what RFDETRTrainable emits: query groups at TRAIN, the eval-mode queries otherwise."""

    _category = NodeCategory.MODEL
    _tags = frozenset({NodeTag.SEGMENTATION})
    INPUT_SPECS = {
        "rgb_image": PortSpec(dtype=torch.float32, shape=(-1, -1, -1, -1)),
        "context": PortSpec(dtype=Context, shape=(), optional=True),
    }
    OUTPUT_SPECS = {
        "outputs": PortSpec(dtype=dict, shape=()),
        "targets": PortSpec(dtype=list, shape=()),
    }

    def forward(self, rgb_image: torch.Tensor, context: Context | None = None, **_) -> dict:
        in_train = context is not None and context.stage == ExecutionStage.TRAIN
        queries = QUERIES * GROUPS if in_train else QUERIES
        return {"outputs": _outputs(queries), "targets": _targets()}


def _weighted(criterion, outputs: dict, targets: list) -> torch.Tensor:
    loss_dict = criterion(outputs, targets)
    weights = criterion.weight_dict
    terms = [loss_dict[k] * weights[k] for k in loss_dict if k in weights]
    return torch.stack([t.reshape(()) for t in terms]).sum()


def _pipeline(loss_node: RFDETRCriterionLoss) -> tuple[CuvisPipeline, Node]:
    pipe = CuvisPipeline("criterion_loss_mode")
    model = _FakeTrainable(name="model")
    pipe.connect(model.outputs.outputs, loss_node.inputs.outputs)
    pipe.connect(model.outputs.targets, loss_node.inputs.targets)
    return pipe, model


def _loss(pipe: CuvisPipeline, stage: ExecutionStage) -> torch.Tensor:
    batch = {"rgb_image": torch.zeros(1, 4, 4, 3)}
    torch.manual_seed(0)  # the matcher and the mask loss sample random points
    return pipe.forward(batch=batch, stage=stage)[("loss", "loss")]


def _assert_train_mode_misfits(call, eval_loss: torch.Tensor) -> None:
    """The train-mode criterion on eval-mode outputs: RF-DETR 1.9 raises, 1.8 splits the
    200 queries into 13 groups of 15 without an error and returns another loss."""
    torch.manual_seed(0)
    try:
        loss = call()
    except ValueError as exc:
        assert "divisible by group_detr" in str(exc)
        return
    assert not torch.equal(loss, eval_loss)


def test_the_train_mode_criterion_misfits_eval_mode_outputs(loss_node) -> None:
    """The failure the node guards against, straight from RF-DETR."""
    loss_node.criterion.eval()
    torch.manual_seed(0)
    eval_loss = _weighted(loss_node.criterion, _outputs(QUERIES), _targets())
    loss_node.criterion.train()
    _assert_train_mode_misfits(
        lambda: _weighted(loss_node.criterion, _outputs(QUERIES), _targets()), eval_loss
    )


@pytest.mark.parametrize("stage", [ExecutionStage.VAL, ExecutionStage.TEST])
def test_val_and_test_loss_in_train_mode_equals_the_eval_mode_loss(loss_node, stage) -> None:
    pipe, model = _pipeline(loss_node)
    model.eval()
    loss_node.eval()
    expected = _loss(pipe, stage)

    model.train()
    loss_node.train()
    loss = _loss(pipe, stage)
    assert math.isfinite(float(loss))
    assert torch.equal(loss, expected)
    assert loss_node.criterion.training  # mode restored afterwards


def test_without_context_the_node_mode_decides(loss_node) -> None:
    loss_node.eval()
    torch.manual_seed(0)
    eval_loss = loss_node(_outputs(QUERIES), _targets())["loss"]
    assert math.isfinite(float(eval_loss))
    loss_node.train()
    torch.manual_seed(0)
    assert math.isfinite(float(loss_node(_outputs(QUERIES * GROUPS), _targets())["loss"]))
    _assert_train_mode_misfits(lambda: loss_node(_outputs(QUERIES), _targets())["loss"], eval_loss)


def test_context_port_is_optional() -> None:
    assert RFDETRCriterionLoss.INPUT_SPECS["context"].optional


def test_train_loss_keeps_the_query_groups(loss_node) -> None:
    pipe, model = _pipeline(loss_node)
    model.train()
    loss_node.train()
    loss = _loss(pipe, ExecutionStage.TRAIN)

    torch.manual_seed(0)
    expected = _weighted(loss_node.criterion, _outputs(QUERIES * GROUPS), _targets())
    assert loss_node.criterion.training
    assert math.isfinite(float(loss))
    assert torch.equal(loss, expected)
