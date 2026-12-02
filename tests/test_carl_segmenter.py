"""CarlSegmenter: lazy construction (no CARL import) and the preprocessing golden reference."""

import pickle
import sys

import numpy as np
import pytest
import torch

from cuvis_ai_rfdetr.node.carl_segmenter import CarlSegmenter


def test_construction_is_lazy_and_records_hparams():
    node = CarlSegmenter(
        checkpoint_path="c.ckpt",
        config_path="c.yaml",
        carl_repo="/nowhere",
        image_size=64,
        score_class=1,
    )
    assert node._model is None
    assert node.hparams["image_size"] == 64
    assert node.hparams["score_class"] == 1


def test_preprocess_matches_training_recipe():
    g = torch.Generator().manual_seed(0)
    cube = torch.rand((2, 10, 12, 61), generator=g) * 3000.0 + 100.0
    out = CarlSegmenter.preprocess(cube, 16)
    assert out.shape == (2, 61, 16, 16)
    x = cube.clone()
    for b in range(2):  # per-cube scalar min-max
        x[b] = (x[b] - x[b].min()) / (x[b].max() - x[b].min())
    x = x.permute(0, 3, 1, 2)
    for b in range(2):  # per-cube z-score
        x[b] = (x[b] - x[b].mean()) / (x[b].std() + 1e-6)
    ref = torch.nn.functional.interpolate(x, size=(16, 16), mode="bilinear", align_corners=False)
    assert torch.allclose(out, ref, atol=1e-5)


def test_band_step_and_compile_hparams_round_trip():
    node = CarlSegmenter(
        checkpoint_path="c.ckpt",
        config_path="c.yaml",
        carl_repo="/nowhere",
        band_step=2,
        compile=True,
        compile_cache_dir="/cache",
    )
    assert node.hparams["band_step"] == 2 and node.hparams["compile"] is True
    assert node.band_step == 2 and node.compile is True
    assert node.hparams["compile_cache_dir"] == "/cache"


class _NotAWeight:
    """Stand-in for an arbitrary unpickled object a weights-only loader must refuse."""

    def __init__(self) -> None:
        self.payload = "not a tensor"


_FAKE_TRAINER = """
import torch


class ViTAdapterTrainer(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.model = torch.nn.Linear(2, 2)
"""


def _carl_module_names() -> list[str]:
    return [name for name in sys.modules if name.split(".")[0] == "segmentation_heads"]


@pytest.fixture
def isolated_carl_import(monkeypatch):
    """Hide imported CARL modules during the test, drop the fake ones it imports, restore the rest."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    hidden = {name: sys.modules.pop(name) for name in _carl_module_names()}
    yield
    for name in _carl_module_names():
        del sys.modules[name]
    sys.modules.update(hidden)


def _fake_carl(tmp_path, checkpoint: dict) -> CarlSegmenter:
    """A CARL checkout with a two-weight trainer, its config and ``checkpoint`` saved next to it."""
    trainer = tmp_path / "carl" / "segmentation_heads" / "upernet" / "trainer.py"
    trainer.parent.mkdir(parents=True)
    trainer.write_text(_FAKE_TRAINER)
    (tmp_path / "cfg.yaml").write_text("image_size: 16\n")
    torch.save(checkpoint, tmp_path / "c.ckpt")
    node = CarlSegmenter(
        checkpoint_path=str(tmp_path / "c.ckpt"),
        config_path=str(tmp_path / "cfg.yaml"),
        carl_repo=str(tmp_path / "carl"),
    )
    node._device = torch.device("cpu")
    return node


def _lightning_checkpoint() -> dict:
    """The keys a Lightning checkpoint carries, with plain values only."""
    weight = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    return {
        "epoch": 3,
        "global_step": 120,
        "pytorch-lightning_version": "2.6.6",
        "state_dict": {"model.weight": weight, "model.bias": torch.ones(2)},
        "hyper_parameters": {"cfg": {"image_size": 16, "classes": ["background", "shell"]}},
        "optimizer_states": [{"state": {}, "param_groups": [{"lr": 1e-4, "params": [0, 1]}]}],
        "lr_schedulers": [],
    }


@pytest.mark.usefixtures("isolated_carl_import")
def test_ensure_model_loads_a_lightning_checkpoint_with_plain_metadata(tmp_path):
    node = _fake_carl(tmp_path, _lightning_checkpoint())
    model = node._ensure_model()
    assert torch.equal(model.model.weight, torch.arange(4, dtype=torch.float32).reshape(2, 2))
    assert torch.equal(model.model.bias, torch.ones(2))
    assert not model.training


@pytest.mark.usefixtures("isolated_carl_import")
def test_ensure_model_refuses_a_checkpoint_carrying_an_arbitrary_object(tmp_path):
    checkpoint = _lightning_checkpoint()
    checkpoint["extra"] = _NotAWeight()
    node = _fake_carl(tmp_path, checkpoint)
    with pytest.raises(pickle.UnpicklingError) as refused:
        node._ensure_model()
    message = str(refused.value)
    assert str(tmp_path / "c.ckpt") in message
    assert "state_dict" in message
    assert "Python caller" in message
    assert "torch.serialization.add_safe_globals" in message
    assert isinstance(refused.value.__cause__, pickle.UnpicklingError)
    assert node._model is None


@pytest.mark.usefixtures("isolated_carl_import")
def test_ensure_model_names_the_path_when_checkpoint_path_is_not_a_checkpoint(tmp_path):
    node = _fake_carl(tmp_path, _lightning_checkpoint())
    node.checkpoint_path = str(tmp_path / "cfg.yaml")
    with pytest.raises(pickle.UnpicklingError) as refused:
        node._ensure_model()
    message = str(refused.value)
    assert f"could not load {tmp_path / 'cfg.yaml'}" in message
    assert node._model is None


@pytest.mark.usefixtures("isolated_carl_import")
def test_ensure_model_loads_the_resaved_state_dict_of_a_refused_numpy_checkpoint(tmp_path):
    checkpoint = _lightning_checkpoint()
    checkpoint["hyper_parameters"]["cfg"]["lr"] = np.float64(1e-4)
    node = _fake_carl(tmp_path, checkpoint)
    with pytest.raises(pickle.UnpicklingError):
        node._ensure_model()
    torch.save(checkpoint["state_dict"], tmp_path / "c.ckpt")
    model = node._ensure_model()
    assert torch.equal(model.model.weight, torch.arange(4, dtype=torch.float32).reshape(2, 2))
