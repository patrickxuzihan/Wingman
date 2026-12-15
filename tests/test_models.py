"""Network, training and export. Needs PyTorch and ONNX Runtime, so it runs on Colab."""

import dataclasses
import json

import numpy as np
import pytest

from q1_fixtures import make_pack

torch = pytest.importorskip("torch")

from wingman import q1  # noqa: E402
from wingman.models.tinynet import TinyNet, count_parameters, fused_copy, q1_loss  # noqa: E402
from wingman.models.training import (  # noqa: E402
    BEST,
    LAST,
    PackDataset,
    load_state,
    stage_weights_name,
    train,
)
from wingman.protocol import load_protocol  # noqa: E402
from wingman.q1_config import Stage, load_config  # noqa: E402

PROTOCOL = load_protocol()


@pytest.fixture
def config():
    """A micro version of the real settings that trains in seconds on a CPU."""
    return dataclasses.replace(
        load_config(),
        widths=(4,),
        batch_size=4,
        num_workers=0,
        warmup_steps=2,
        stages=(Stage("synthetic", "synthetic_train", 2, 3e-3), Stage("real", "train", 3, 3e-3)),
    )


@pytest.fixture
def packs(tmp_path):
    directory = tmp_path / "packs"
    make_pack(directory, "synthetic_train", {"blender": 0}, frames=8)
    make_pack(directory, "train", {"a/01": 1}, frames=8)
    make_pack(directory, "val", {"a/02": 2}, frames=4)
    return directory


def targets_as_output(pack_dir, name):
    """Batch tensors of a whole split, without augmentation."""
    data = PackDataset(pack_dir, name)
    return [torch.stack(t) for t in zip(*(data[i] for i in range(len(data))), strict=True)]


# --- network --------------------------------------------------------------------


def test_output_grid_matches_the_targets() -> None:
    confidence, regression = TinyNet(4)(torch.zeros(2, 1, 320, 320))
    assert confidence.shape == (2, 1, 40, 40)
    assert regression.shape == (2, 3, 40, 40)


def test_wider_networks_are_larger_but_stay_tiny() -> None:
    sizes = [count_parameters(fused_copy(TinyNet(w))) for w in load_config().widths]
    assert sizes == sorted(set(sizes))
    assert sizes[-1] < 1_000_000


def test_folding_batch_norm_changes_nothing() -> None:
    torch.manual_seed(0)
    model = TinyNet(4)
    x = torch.rand(4, 1, 320, 320)
    model.train()(x)  # gives the batch normalisation real statistics
    expected = model.eval()(x)
    fused = fused_copy(model)
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in fused.modules())
    for a, b in zip(fused(x), expected, strict=True):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


# --- loss ------------------------------------------------------------------------


def test_loss_is_near_zero_for_the_right_answer(packs, config) -> None:
    _, confidence, regression, mask = targets_as_output(packs, "train")
    right = torch.where(mask, 20.0, -20.0)[:, None]
    losses = q1_loss(right, regression, confidence, regression, mask, config.loss)
    assert float(losses["total"]) < 1e-6
    wrong = q1_loss(-right, regression + 0.5, confidence, regression, mask, config.loss)
    assert float(wrong["confidence"]) > 1
    assert float(wrong["distance"]) == pytest.approx(0.5, abs=1e-4)
    assert float(wrong["offset"]) == pytest.approx(1.0, abs=1e-4)  # 0.5 in u and in v


def test_loss_is_finite_without_any_drone(config) -> None:
    zeros = torch.zeros(2, 40, 40)
    losses = q1_loss(
        torch.zeros(2, 1, 40, 40),
        torch.zeros(2, 3, 40, 40),
        zeros,
        torch.zeros(2, 3, 40, 40),
        zeros.bool(),
        config.loss,
    )
    assert torch.isfinite(losses["total"])


# --- training ----------------------------------------------------------------------


def test_training_resumes_exactly_where_it_stopped(packs, config, tmp_path) -> None:
    """Stop after every epoch, as if Colab disconnected each time, and compare."""
    options = {"width": 4, "seed": 0, "pack_dir": packs}
    assert train(config, run_dir=tmp_path / "straight", **options)
    sessions = 0
    while not train(config, run_dir=tmp_path / "cut", max_epochs_this_session=1, **options):
        sessions += 1
        assert sessions < 10
    assert sessions >= 4
    for name in (BEST, stage_weights_name("synthetic"), stage_weights_name("real")):
        straight, cut = (load_state(tmp_path / d / name) for d in ("straight", "cut"))
        for key, value in straight.items():
            torch.testing.assert_close(cut[key], value, atol=1e-5, rtol=1e-4)
    histories = [
        json.loads((tmp_path / d / "history.json").read_text()) for d in ("straight", "cut")
    ]
    assert [(h["stage"], h["epoch"]) for h in histories[1]] == [
        ("synthetic", 1), ("synthetic", 2), ("real", 1), ("real", 2), ("real", 3),
    ]  # fmt: skip
    assert len(histories[0]) == 5
    assert not list((tmp_path / "cut").glob("*.partial"))


def test_a_finished_run_is_not_trained_again(packs, config, tmp_path) -> None:
    options = {"width": 4, "seed": 0, "pack_dir": packs, "run_dir": tmp_path / "run"}
    train(config, **options)
    before = (tmp_path / "run" / LAST).stat().st_mtime_ns
    assert train(config, **options)
    assert (tmp_path / "run" / LAST).stat().st_mtime_ns == before


def test_resuming_with_other_settings_is_refused(packs, config, tmp_path) -> None:
    options = {"width": 4, "pack_dir": packs, "run_dir": tmp_path / "run"}
    train(config, seed=0, max_epochs_this_session=1, **options)
    with pytest.raises(ValueError, match="other settings"):
        train(config, seed=1, **options)


def test_training_learns(packs, config, tmp_path) -> None:
    config = dataclasses.replace(config, stages=(Stage("real", "train", 25, 5e-3),))
    train(config, width=8, seed=0, pack_dir=packs, run_dir=tmp_path / "run")
    history = json.loads((tmp_path / "run" / "history.json").read_text())
    assert history[-1]["train"]["total"] < 0.8 * history[0]["train"]["total"]


# --- export ---------------------------------------------------------------------------


@pytest.fixture
def exported(packs, tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from wingman.models.export import export_float, quantize
    from wingman.pack import PackedSplit

    torch.manual_seed(0)
    model = TinyNet(8)
    pack = PackedSplit(packs, "train")
    images = np.asarray(pack.images[:])
    model.train()(torch.from_numpy(q1.prepare_input(images)))
    float_path, int8_path = tmp_path / "float.onnx", tmp_path / "int8.onnx"
    export_float(model, float_path, PROTOCOL.q1_size_wh)
    settings = dataclasses.replace(load_config().quantization, calibration_frames=4)
    ids = quantize(float_path, int8_path, pack, settings)
    return model.eval(), images, float_path, int8_path, ids


def test_onnx_gives_the_same_output_as_torch(exported) -> None:
    from wingman.inference import sigmoid
    from wingman.q1_eval import OnnxQ1Model

    model, images, float_path, _, _ = exported
    with torch.no_grad():
        confidence, regression = model(torch.from_numpy(q1.prepare_input(images)))
    expected = np.concatenate([sigmoid(confidence.numpy()), regression.numpy()], axis=1)
    found = OnnxQ1Model(float_path, PROTOCOL.latency)(images)
    assert found.shape == (8, q1.CHANNELS, 40, 40)
    np.testing.assert_allclose(found, expected, atol=1e-3)


def test_int8_model_is_quantized_and_stays_close(exported) -> None:
    import onnx

    from wingman.q1_eval import OnnxQ1Model

    _, images, float_path, int8_path, ids = exported
    assert len(ids) == 4
    operators = [node.op_type for node in onnx.load(str(int8_path)).graph.node]
    assert operators.count("QuantizeLinear") > 5
    a, b = (OnnxQ1Model(p, PROTOCOL.latency)(images) for p in (float_path, int8_path))
    assert np.abs(a - b).mean() < 0.1
    assert not np.array_equal(a, b)


def test_latency_of_an_exported_model(exported) -> None:
    from wingman.inference import measure_latency

    latency = dataclasses.replace(PROTOCOL.latency, warmup_runs=1, timed_runs=3)
    result = measure_latency(exported[2], latency, PROTOCOL.q1_size_wh)
    assert 0 < result["median_ms"] <= result["p90_ms"]
