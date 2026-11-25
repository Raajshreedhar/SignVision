"""The camera-free UI check tool (src/ui/check.py): screenshots, the A/B timing run and the weights guard."""

import time

import cv2
import numpy as np
import pytest

from src import config
from src.ui import check
from tests.ui_fakes import HAND, FakeClassifier, FakeDetector, gray_frame, make_pipeline


def test_shots_writes_19_pngs_at_their_window_sizes_and_an_index(qapp, tmp_path, capsys):
    assert check.main(["shots", "--out", str(tmp_path)]) == 0
    plan = check.shot_plan()
    assert len(plan) == 19
    pngs = sorted(p.name for p in tmp_path.glob("*.png"))
    assert pngs == sorted(f"{stem}.png" for _, stem, _, _, _, _ in plan)
    for _, stem, size, _, _, _ in plan:
        image = cv2.imread(str(tmp_path / f"{stem}.png"))
        w, h = check.SIZES[size]
        assert image is not None and image.shape == (h, w, 3), stem  # offscreen: device pixel ratio 1
    index = (tmp_path / "index.md").read_text(encoding="utf-8")
    assert all(f"`{name}`" in index for name in pngs)
    assert "offscreen platform shows neither" in capsys.readouterr().err


def test_synthetic_capture_keeps_the_frame_rate_and_calls_on_limit():
    calls = []
    capture = check.SyntheticCapture(gray_frame(), fps=100, limit=3, on_limit=lambda: calls.append(True))
    t = time.perf_counter()
    for _ in range(3):
        ok, frame = capture.read()
        assert ok and frame.shape == (720, 1280, 3)
    assert time.perf_counter() - t >= 0.019  # frames 1 and 2 come 10 ms apart
    assert calls == [True]


def test_run_ab_reports_both_phases_and_a_verdict(qapp):
    pipeline = make_pipeline(FakeDetector([HAND], delay_s=0.02), FakeClassifier())
    result = check.run_ab(pipeline, gray_frame(), frames=5, warmup=1, reps=1, fps=0, device="cpu")
    assert [(p["kind"], p["n"]) for p in result["phases"]] == [("A", 5), ("B", 5)]
    a, b = result["phases"]
    assert "paints" not in a
    assert b["paints"] >= 1 and b["read_to_paint_ms"]["n"] == b["paints"]
    assert result["pooled"]["A"]["total_ms"]["n"] == result["pooled"]["B"]["total_ms"]["n"] == 5
    assert result["verdict"] in ("no-drop", "drop")
    assert result["a_det_p50_spread_ms"] == 0  # one A phase
    assert np.isfinite(result["ratio_det_p50"]) and np.isfinite(result["ratio_total_p50"])


def test_perf_exits_1_when_the_detector_weights_are_missing(qapp, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "DET_WEIGHTS", tmp_path / "missing.pt")
    with pytest.raises(SystemExit) as exc:
        check.main(["perf", "--frames", "1", "--reps", "1"])
    assert exc.value.code == 1
    assert "src.train_detector" in capsys.readouterr().err
