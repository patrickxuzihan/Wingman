import csv
import dataclasses
import json

import numpy as np
import pytest

from q1_fixtures import make_pack
from wingman import q1
from wingman.inference import file_record, sigmoid, time_calls
from wingman.protocol import load_protocol
from wingman.q1_config import Augment, learning_rate, load_config, model_name, parse_config
from wingman.q1_eval import (
    MIN_SCORE,
    choose_threshold,
    detect,
    evaluate_split,
    true_positive_flags,
    write_predictions,
)
from wingman.runinfo import is_valid_run_id
from wingman.splits import load_splits

PROTOCOL = load_protocol()


def oracle(pack, false_alarm: float = 0.0, miss_every: int = 0):
    """A stand-in model that knows the answers, with optional mistakes."""
    position = iter(range(len(pack)))

    def model(images):
        outputs = []
        for _ in images:
            i = next(position)
            t = q1.encode(pack.frame(i).annotation)
            out = np.concatenate([t.confidence[None] * 0.9, t.regression])
            if miss_every and i % miss_every == 0:
                out[q1.CONFIDENCE] = 0
            if false_alarm:
                out[q1.CONFIDENCE, 0, 0] = false_alarm  # no drone is ever in this corner
            outputs.append(out)
        return np.stack(outputs)

    return model


# --- settings ------------------------------------------------------------------


def test_committed_settings_use_known_splits() -> None:
    config, splits = load_config(), load_splits("imrc")
    assert len(config.widths) >= 3
    used = {s.split for s in config.stages} | {config.quantization.calibration_split}
    assert used <= set(splits)
    assert parse_config(config.to_dict()) == config


def test_training_on_a_test_split_is_refused() -> None:
    raw = load_config().to_dict()
    raw["stages"][1]["split"] = "test_downwash"
    with pytest.raises(ValueError, match="test splits"):
        parse_config(raw)


def test_a_typo_in_the_settings_is_an_error() -> None:
    raw = load_config().to_dict()
    raw["batchsize"] = raw.pop("batch_size")
    with pytest.raises(TypeError):
        parse_config(raw)


def test_learning_rate_warms_up_then_decays() -> None:
    rates = [learning_rate(i, 1000, 1.0, 50) for i in range(1000)]
    assert rates[0] == pytest.approx(0.02)
    assert max(rates) == pytest.approx(1.0)
    assert int(np.argmax(rates)) in (49, 50)
    assert rates[-1] == pytest.approx(0.01)
    assert learning_rate(0, 1, 1.0, 200) > 0  # a one-step run still trains


def test_model_names_give_valid_run_ids() -> None:
    assert is_valid_run_id(f"20270101_imrc_{model_name(16, 'int8')}_s0")


# --- augmentation ---------------------------------------------------------------


def test_flip_moves_labels_with_the_pixels(tmp_path) -> None:
    pack = make_pack(tmp_path, "train", {"a/01": 3})
    i = next(i for i in range(len(pack)) if len(pack.frame(i).annotation.drones) == 1)
    frame = pack.frame(i).annotation
    image = np.zeros((320, 320), np.uint8)
    u, v = (round(x) for x in frame.drones[0].center_uv)
    image[v, u] = 255
    flipped, mirrored = q1.flip(image, frame)
    (row,), (col,) = np.nonzero(flipped)
    assert (col, row) == pytest.approx(mirrored.drones[0].center_uv, abs=0.51)
    before, after = (np.linalg.norm(f.drones[0].p_camera) for f in (frame, mirrored))
    assert before == pytest.approx(after)
    twice = q1.flip(flipped, mirrored)[1]
    np.testing.assert_allclose(twice.drones[0].bbox_xyxy, frame.drones[0].bbox_xyxy)


def test_augmentation_is_repeatable_and_off_when_neutral(tmp_path) -> None:
    pack = make_pack(tmp_path, "train", {"a/01": 3})
    image, frame = np.array(pack.images[1]), pack.frame(1).annotation
    settings = load_config().augment
    a, b = (q1.augment(image, frame, settings, np.random.default_rng(5))[0] for _ in range(2))
    np.testing.assert_array_equal(a, b)
    assert a.dtype == np.uint8
    assert not np.array_equal(a, image)
    neutral = Augment(0.0, (1.0, 1.0), (0.0, 0.0), 0.0)
    same, label = q1.augment(image, frame, neutral, np.random.default_rng(5))
    np.testing.assert_array_equal(same, image)
    assert label == frame


# --- evaluation -------------------------------------------------------------------


def test_a_perfect_model_scores_perfectly(tmp_path) -> None:
    val = make_pack(tmp_path, "val", {"a/01": 1})
    test = make_pack(tmp_path, "test", {"b/01": 2, "b/02": 3})
    threshold = choose_threshold(val, detect(oracle(val), val, batch=4), PROTOCOL)
    result = evaluate_split(test, detect(oracle(test), test, batch=4), threshold, PROTOCOL)
    assert result["frames"] == 18
    assert set(result["per_sequence"]) == {"b/01", "b/02"}
    assert result["overall"]["detection"]["precision"] == 1.0
    assert result["overall"]["detection"]["recall"] == 1.0
    assert result["overall"]["errors"]["position_m"]["mean"] < 1e-6
    counts = [r["errors"]["position_m"]["count"] for r in result["per_sequence"].values()]
    assert sum(counts) == result["overall"]["errors"]["position_m"]["count"] == 18


def test_the_threshold_removes_weak_false_alarms(tmp_path) -> None:
    val = make_pack(tmp_path, "val", {"a/01": 1})
    found = detect(oracle(val, false_alarm=0.5), val)
    threshold = choose_threshold(val, found, PROTOCOL)
    assert 0.5 < threshold <= 0.9
    loose = evaluate_split(val, found, 0.1, PROTOCOL)["overall"]["detection"]
    strict = evaluate_split(val, found, threshold, PROTOCOL)["overall"]["detection"]
    assert loose["false_positives"] == 9
    assert strict["false_positives"] == 0


def test_missed_drones_lower_recall_only(tmp_path) -> None:
    test = make_pack(tmp_path, "test", {"a/01": 1})
    found = detect(oracle(test, miss_every=2), test)
    detection = evaluate_split(test, found, 0.5, PROTOCOL)["overall"]["detection"]
    assert detection["precision"] == 1.0
    assert 0 < detection["recall"] < 1


def test_a_model_that_finds_nothing_is_scored_not_fatal(tmp_path) -> None:
    val = make_pack(tmp_path, "val", {"a/01": 1})
    found = detect(lambda images: np.zeros((len(images), q1.CHANNELS, 40, 40)), val)
    threshold = choose_threshold(val, found, PROTOCOL)
    assert threshold == MIN_SCORE
    result = evaluate_split(val, found, threshold, PROTOCOL)
    assert result["overall"]["detection"]["recall"] == 0
    json.dumps(result, allow_nan=False)


def test_the_threshold_is_never_chosen_on_test_data(tmp_path) -> None:
    test = make_pack(tmp_path, "test", {"a/01": 1})
    with pytest.raises(ValueError, match="test split"):
        choose_threshold(test, detect(oracle(test), test), PROTOCOL)


def test_each_drone_counts_once(tmp_path) -> None:
    pack = make_pack(tmp_path, "val", {"a/01": 1})
    frame = next(
        pack.frame(i).annotation
        for i in range(len(pack))
        if len(pack.frame(i).annotation.drones) == 1
    )
    u, v = frame.drones[0].center_uv
    found = [q1.Detection((u + 3, v), 1.0, 0.6), q1.Detection((u + 5, v), 1.0, 0.9)]
    assert true_positive_flags(found, frame, 16.0).tolist() == [False, True]


def test_predictions_are_written_one_per_row(tmp_path) -> None:
    pack = make_pack(tmp_path, "test", {"a/01": 1})
    found = detect(oracle(pack), pack)
    write_predictions(tmp_path / "predictions_test.csv", pack, found)
    with (tmp_path / "predictions_test.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == sum(map(len, found)) == 9
    assert rows[0]["frame_id"].startswith("a/01/")


# --- latency ------------------------------------------------------------------------


def test_latency_skips_the_warm_up() -> None:
    latency = dataclasses.replace(PROTOCOL.latency, warmup_runs=3, timed_runs=10)
    calls, now = [], [0.0]

    def call():
        calls.append(1)
        now[0] += 1.0 if len(calls) <= 3 else 0.002  # slow at first

    result = time_calls(call, latency, clock=lambda: now[0])
    assert len(calls) == 13
    assert result["median_ms"] == pytest.approx(2.0)
    assert result["p90_ms"] == pytest.approx(2.0)


def test_file_record_and_sigmoid(tmp_path) -> None:
    (tmp_path / "m.bin").write_bytes(b"abc")
    record = file_record(tmp_path / "m.bin")
    assert record["onnx_bytes"] == 3
    assert record["onnx_sha256"].startswith("ba7816bf")
    np.testing.assert_allclose(sigmoid(np.array([-1e4, 0.0, 1e4])), [0, 0.5, 1], atol=1e-9)
