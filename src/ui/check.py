"""Developer checks for the Qt window that never open the camera: screenshots and window timing.

    .venv/bin/python -m src.ui.check shots [--out DIR]
    .venv/bin/python -m src.ui.check perf [--device auto|mps|cpu] [--frames 200] [--warmup 10] [--reps 3] [--fps 0]

shots renders the real MainWindow with fixed, camera-free states (a
synthetic frame made of the repo's own CC0 guide photos) in light and dark
appearance at three window sizes, with and without the guide, and saves
QWidget.grab() PNGs plus an index.md (default folder models/reports/ui_shots,
gitignored). Run it on the native platform: offscreen shows neither the macOS
style nor dark mode, and it warns when used there. macOS draws the title bar
itself, so the PNGs leave its band empty.

perf runs the real models and the real window code on one synthetic frame
(src.benchmark.make_frame) and alternates two kinds of phases: A runs the
LiveWorker alone (snapshots taken, never painted), B runs it with a shown
MainWindow wired as in the app. It runs on the offscreen platform at
QT_SCALE_FACTOR=2 (Retina-size painting without a window on screen) unless a
QApplication already exists. The verdict is 'no-drop' when B's pooled
detector p50 is at most 1.10 x A's, or within the spread of A's per-phase
p50s, and, with --fps 30, B keeps at least 29 FPS. Results are merged into
models/reports/benchmark_<device>.json under 'ui:fps-<fps>' next to the
src.benchmark entries.
"""

import argparse
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Qt, Signal, Slot
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication

from src import config
from src.cli import DEVICE_CHOICES, int_range
from src.perf import LatencyTracker
from src.pipeline import FrameResult
from src.state_machine import CommitStateMachine
from src.tracking import Detection, Selection
from src.ui.window import MainWindow, wire
from src.ui.worker import LiveWorker, Snapshot

SIZES = {"small": (760, 520), "default": (1180, 780), "large": (1440, 900)}
PERF_WINDOW = SIZES["default"]
DET_RATIO_LIMIT = 1.10
THROTTLED_MIN_FPS = 29.0  # B's loop rate with --fps 30
BOX = Detection(452, 172, 828, 548, 0.93)
OTHER = Detection(930, 310, 1110, 490, 0.61)
TRACKING_HUD = {"fps": 29.9, "det_ms": 6.4, "cls_ms": 4.6, "device": "mps"}
STATE_NOTES = {
    "tracking": "signing hand tracked (A 97%) with one other hand; text HELLO WORLD",
    "held": "signing hand briefly lost (dashed box, A 86%); text HELLO WORLD",
    "nohand": "no hand in view (No hand → NOTHING); empty text shows the placeholder",
    "waiting": "before the first camera frame (Waiting for the camera…); empty text",
}


# --- screenshots ----------------------------------------------------------------


class StaticController(QObject):
    """The window's controller protocol with a fixed text and snapshot (None: the waiting state)."""

    frame_ready = Signal()

    def __init__(self, text, snapshot):
        super().__init__()
        self._text = text
        self._snapshot = snapshot

    def take_snapshot(self):
        return self._snapshot

    def text(self):
        return self._text

    def delete_last(self):
        self._text = self._text[:-1]
        return self._text

    def clear_text(self):
        self._text = ""
        return self._text

    def stop(self):
        pass


def synthetic_frame(hands=True):
    """A 1280x720 BGR vertical gray gradient; with ``hands``, the guide's A and B photos pasted in."""
    import cv2

    column = np.linspace(40, 200, config.CAMERA_HEIGHT).astype(np.uint8)
    frame = np.repeat(np.tile(column[:, None], (1, config.CAMERA_WIDTH))[:, :, None], 3, axis=2)
    if hands:
        for name, side, (x, y) in (("A", 400, (440, 160)), ("B", 200, (920, 300))):
            photo = cv2.imread(str(config.GUIDE_DIR / f"{name}.jpg"))
            if photo is not None:
                frame[y:y + side, x:x + side] = cv2.resize(photo, (side, side), interpolation=cv2.INTER_LINEAR)
    return frame


def _image(frame):
    from PySide6.QtGui import QImage

    h, w = frame.shape[:2]
    return QImage(frame.data, w, h, frame.strides[0], QImage.Format.Format_BGR888).copy()


def _result(selection, label, conf, cls_ms):
    probs = np.eye(config.NUM_CLASSES, dtype=np.float32)[config.CLASSES.index(label)]
    return FrameResult(selection, probs, probs, label, conf, TRACKING_HUD["det_ms"], cls_ms or 0.0,
                       cls_ms is not None)


def state(name):
    """(text, snapshot) of a screenshot state: tracking, held, nohand or waiting (snapshot None)."""
    if name == "waiting":
        return "", None
    if name == "tracking":
        selection, label, conf, cls_ms, text = Selection(BOX, 1, False, [OTHER], BOX), "A", 0.97, 4.6, "HELLO WORLD"
    elif name == "held":
        selection, label, conf, cls_ms, text = Selection(BOX, 1, True, [], BOX), "A", 0.86, 4.6, "HELLO WORLD"
    elif name == "nohand":
        selection, label, conf, cls_ms, text = None, "NOTHING", 1.0, None, ""
    else:
        raise ValueError(f"unknown state {name!r}")
    hud = {**TRACKING_HUD, "cls_ms": cls_ms}
    frame = synthetic_frame(hands=selection is not None)
    snapshot = Snapshot(image=_image(frame), result=_result(selection, label, conf, cls_ms), hud=hud,
                        read_at=time.perf_counter())
    return text, snapshot


def shot_plan():
    """(appearance, file stem, size, state, guide open, guide scrolled to the end) for the 19 screenshots."""
    plan = []
    for scheme in ("light", "dark"):
        plan += [(scheme, f"{scheme}-{size}", size, "tracking", False, False) for size in SIZES]
        plan += [(scheme, f"{scheme}-{size}-guide", size, "tracking", True, False) for size in SIZES]
        plan += [
            (scheme, f"{scheme}-default-guide-end", "default", "tracking", True, True),
            (scheme, f"{scheme}-default-held", "default", "held", False, False),
            (scheme, f"{scheme}-default-nohand", "default", "nohand", False, False),
        ]
        if scheme == "light":
            plan.append((scheme, "light-default-waiting", "default", "waiting", False, False))
    return plan


def _render(app, path, size, state_name, guide, scroll_end):
    text, snapshot = state(state_name)
    window = MainWindow(StaticController(text, snapshot))
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.resize(*SIZES[size])
    window.show()
    window.apply_snapshot()
    if guide:
        window.guide_action.setChecked(True)
        if scroll_end:
            app.processEvents()
            window.guide.scroll_to_end()
    app.processEvents()
    app.processEvents()
    saved = window.grab().save(str(path))
    window.close()
    if not saved:
        raise OSError(f"could not write {path}")


def shots(out):
    """Render the 19 screenshots and index.md into ``out``; returns the exit code."""
    app = QApplication.instance() or QApplication(sys.argv[:1])
    if app.platformName() == "offscreen":
        print("WARNING: the offscreen platform shows neither the macOS style nor dark mode; run this without "
              "QT_QPA_PLATFORM for real screenshots", file=sys.stderr)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    hints = QGuiApplication.styleHints()
    schemes = {"light": Qt.ColorScheme.Light, "dark": Qt.ColorScheme.Dark}
    lines = [
        "# SignVision window screenshots",
        "",
        f"Rendered by `python -m src.ui.check shots` on the {app.platformName()} platform at device pixel ratio "
        f"{app.devicePixelRatio():g}. The top band is the title-bar area, which macOS draws itself.",
        "",
    ]
    current = None
    try:
        for scheme, stem, size, state_name, guide, scroll_end in shot_plan():
            if scheme != current:
                hints.setColorScheme(schemes[scheme])
                app.processEvents()
                current = scheme
            path = out / f"{stem}.png"
            _render(app, path, size, state_name, guide, scroll_end)
            w, h = SIZES[size]
            guide_note = "; guide scrolled to the end" if scroll_end else ("; guide open" if guide else "")
            lines.append(f"- `{path.name}`: {scheme}, {w}×{h} window, {STATE_NOTES[state_name]}{guide_note}")
            print(f"wrote {path}")
    finally:
        hints.setColorScheme(Qt.ColorScheme.Unknown)
    (out / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out / 'index.md'}")
    return 0


# --- window timing --------------------------------------------------------------


class SyntheticCapture:
    """Returns copies of one frame like a camera; at ``fps`` > 0 a new frame is ready every 1/fps s.

    Calls ``on_limit`` (the worker's stop) when the ``limit``-th frame is read.
    """

    def __init__(self, frame, fps, limit, on_limit=None):
        self.frame = frame
        self.fps = fps
        self.limit = limit
        self.on_limit = on_limit
        self.reads = 0
        self._start = None
        self._last = -1

    def read(self):
        if self.fps > 0:
            period = 1.0 / self.fps
            now = time.perf_counter()
            if self._start is None:
                self._start = now
            # The newest frame not returned yet; wait for it when the loop is ahead of the camera.
            k = max(self._last + 1, math.floor((now - self._start) / period))
            wait = self._start + k * period - now
            if wait > 0:
                time.sleep(wait)
            self._last = k
        self.reads += 1
        if self.reads == self.limit and self.on_limit is not None:
            self.on_limit()
        return True, self.frame.copy()


class PhaseTracker(LatencyTracker):
    """LatencyTracker that ignores the first ``skip`` frames and keeps each timed frame's samples and end time."""

    def __init__(self, skip):
        super().__init__()
        self.skip = skip
        self.samples = {"det_ms": [], "cls_ms": [], "total_ms": []}
        self.ends = []

    def record(self, det_ms, cls_ms, total_ms):
        if self.skip > 0:
            self.skip -= 1
            return
        super().record(det_ms, cls_ms, total_ms)
        self.samples["det_ms"].append(float(det_ms))
        if cls_ms is not None:
            self.samples["cls_ms"].append(float(cls_ms))
        self.samples["total_ms"].append(float(total_ms))
        self.ends.append(time.perf_counter())


class _Taker(QObject):
    """Phase A: takes every snapshot the worker announces and paints nothing."""

    def __init__(self, worker):
        super().__init__()
        self.worker = worker
        worker.frame_ready.connect(self.take)

    @Slot()
    def take(self):
        self.worker.take_snapshot()


def _stats(values):
    if not values:
        return {"mean": None, "p50": None, "p95": None, "n": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": round(float(arr.mean()), 3), "p50": round(float(np.percentile(arr, 50)), 3),
            "p95": round(float(np.percentile(arr, 95)), 3), "n": len(values)}


def _phase(kind, rep, pipeline, frame, frames, warmup, fps, device):
    """Run one A or B phase of warmup + frames frames; returns its report and raw samples."""
    app = QApplication.instance()
    pipeline.selector.reset()
    pipeline.smoother.reset()
    machine = CommitStateMachine(config.CLASSES, config.CONFIDENCE_THRESHOLD, config.DEBOUNCE_FRAMES,
                                 config.COOLDOWN_FRAMES)
    tracker = PhaseTracker(skip=warmup)
    capture = SyntheticCapture(frame, fps, limit=warmup + frames)
    worker = LiveWorker(capture, pipeline, machine, tracker, device)
    capture.on_limit = worker.stop
    paints, window, taker = [], None, None
    if kind == "A":
        taker = _Taker(worker)
        worker.finished.connect(app.quit)
    else:
        window = MainWindow(worker)
        window.resize(*PERF_WINDOW)
        window.camera.frame_painted.connect(lambda ms: paints.append((time.perf_counter(), ms)))
        wire(worker, window, app)
        window.show()
    worker.start()
    app.exec()
    worker.wait()
    app.processEvents()  # deliver the worker's last queued signals now, so no stale quit ends the next phase
    if worker.exception is not None:
        raise worker.exception
    del taker, window

    n = len(tracker.samples["total_ms"])
    first_read = tracker.ends[0] - tracker.samples["total_ms"][0] / 1000
    wall_s = tracker.ends[-1] - first_read
    report = {
        "kind": kind, "rep": rep, "n": n,
        **{metric: _stats(tracker.samples[metric]) for metric in ("det_ms", "cls_ms", "total_ms")},
        "loop_fps": round(1000.0 / float(np.mean(tracker.samples["total_ms"])), 2),
        "wall_fps": round(n / wall_s, 2) if wall_s > 0 else None,
    }
    if kind == "B":
        timed = [ms for end, ms in paints if end - ms / 1000 >= first_read - 1e-6]
        report.update(paints=len(timed), display_fps=round(len(timed) / wall_s, 2) if wall_s > 0 else None,
                      read_to_paint_ms=_stats(timed))
    return report, tracker.samples, [ms for _, ms in paints]


def run_ab(pipeline, frame, frames, warmup, reps, fps, device):
    """Alternate A and B phases ``reps`` times and pool them; returns the result dict with the verdict."""
    phases, pooled_samples = [], {"A": {"det_ms": [], "cls_ms": [], "total_ms": []},
                                  "B": {"det_ms": [], "cls_ms": [], "total_ms": [], "read_to_paint_ms": []}}
    for rep in range(1, reps + 1):
        for kind in ("A", "B"):
            report, samples, paint_ms = _phase(kind, rep, pipeline, frame, frames, warmup, fps, device)
            phases.append(report)
            for metric, values in samples.items():
                pooled_samples[kind][metric] += values
            if kind == "B":
                pooled_samples["B"]["read_to_paint_ms"] += paint_ms

    pooled = {}
    for kind, samples in pooled_samples.items():
        pooled[kind] = {metric: _stats(values) for metric, values in samples.items()}
        pooled[kind]["loop_fps"] = round(1000.0 / float(np.mean(samples["total_ms"])), 2)
        walls = [p["wall_fps"] for p in phases if p["kind"] == kind and p["wall_fps"] is not None]
        pooled[kind]["wall_fps"] = round(float(np.mean(walls)), 2) if walls else None
    b_phases = [p for p in phases if p["kind"] == "B"]
    pooled["B"]["paints"] = sum(p["paints"] for p in b_phases)
    displays = [p["display_fps"] for p in b_phases if p["display_fps"] is not None]
    pooled["B"]["display_fps"] = round(float(np.mean(displays)), 2) if displays else None
    a, b = pooled["A"], pooled["B"]
    a_det_p50s = [p["det_ms"]["p50"] for p in phases if p["kind"] == "A"]
    spread = round(max(a_det_p50s) - min(a_det_p50s), 3)
    det_ok = (b["det_ms"]["p50"] <= DET_RATIO_LIMIT * a["det_ms"]["p50"]
              or b["det_ms"]["p50"] - a["det_ms"]["p50"] <= spread)
    fps_ok = fps == 0 or b["loop_fps"] >= THROTTLED_MIN_FPS
    return {
        "fps_throttle": fps,
        "phases": phases,
        "pooled": pooled,
        "ratio_det_p50": round(b["det_ms"]["p50"] / a["det_ms"]["p50"], 3),
        "ratio_total_p50": round(b["total_ms"]["p50"] / a["total_ms"]["p50"], 3),
        "a_det_p50_spread_ms": spread,
        "verdict": "no-drop" if det_ok and fps_ok else "drop",
    }


def _ms(stats):
    return "-" if not stats or not stats["n"] else f"{stats['mean']:.1f}/{stats['p50']:.1f}/{stats['p95']:.1f}"


def _num(value, fmt=".1f"):
    return "-" if value is None else format(value, fmt)


def print_report(result, report_data):
    print(f"\n{'phase':<8} {'n':>5}  {'det ms mean/p50/p95':>20}  {'cls ms mean/p50/p95':>20}  "
          f"{'total ms mean/p50/p95':>22}  {'loop fps':>8}  {'wall fps':>8}  {'paints':>6}  {'disp fps':>8}  "
          f"{'read->paint ms mean/p50/p95':>27}")
    rows = [(f"{p['kind']}{p['rep']}", p) for p in result["phases"]]
    rows += [(f"pooled {kind}", {**stats, "n": stats["total_ms"]["n"]}) for kind, stats in result["pooled"].items()]
    for name, p in rows:
        print(f"{name:<8} {p['n']:>5}  {_ms(p['det_ms']):>20}  {_ms(p['cls_ms']):>20}  {_ms(p['total_ms']):>22}  "
              f"{_num(p.get('loop_fps')):>8}  {_num(p.get('wall_fps')):>8}  {p.get('paints', '-'):>6}  "
              f"{_num(p.get('display_fps')):>8}  {_ms(p.get('read_to_paint_ms')):>27}")
    print("(A: worker only; B: worker + window. Pooled rows: statistics over every timed frame of every phase; "
          "their wall and display fps are phase means.)")
    print(f"\nB/A det p50 {result['ratio_det_p50']:.3f}, total p50 {result['ratio_total_p50']:.3f}; "
          f"spread of A's det p50 {result['a_det_p50_spread_ms']:.2f} ms; verdict: {result['verdict']}")
    bench = {key: entry for key, entry in sorted(report_data.items()) if key.startswith("finetuned:")}
    if bench:
        print("\nsrc.benchmark entries in the same report:")
        for key, entry in bench.items():
            print(f"  {key:<44} fps {entry['fps']:>6.1f}  det {_ms(entry['det_ms'])}  cls {_ms(entry['cls_ms'])}  "
                  f"total {_ms(entry['total_ms'])}  measured {entry.get('measured_at', '?')}")


def perf(args):
    """The perf subcommand; returns the exit code."""
    if QApplication.instance() is None:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        os.environ["QT_SCALE_FACTOR"] = "2"
    from src import app as live_app
    from src.benchmark import make_frame, write_report

    live_app._require_weights()
    from src.yolo_env import resolve_device

    pipeline = live_app.build_pipeline(resolve_device(args.device))
    device = pipeline.detector.device
    frame, frame_desc = make_frame()
    qapp = QApplication.instance() or QApplication(sys.argv[:1])
    print(f"frame: {frame_desc}; {args.reps} x (A, B) phases of {args.warmup} warm-up + {args.frames} timed frames; "
          f"fps throttle {args.fps or 'off'}; platform {qapp.platformName()}, "
          f"QT_SCALE_FACTOR {os.environ.get('QT_SCALE_FACTOR', '1')}", flush=True)
    result = run_ab(pipeline, frame, args.frames, args.warmup, args.reps, args.fps, device)
    result.update(
        device=device, frames=args.frames, reps=args.reps, warmup=args.warmup, frame=frame_desc,
        platform=qapp.platformName(), scale_factor=float(os.environ.get("QT_SCALE_FACTOR", "1")),
        window_size=list(PERF_WINDOW), measured_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    data = write_report(device, f"ui:fps-{args.fps:g}", result)
    print_report(result, data)
    print(f"\nreport: {config.REPORTS_DIR / f'benchmark_{device}.json'} (key ui:fps-{args.fps:g})")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m src.ui.check",
        description="Camera-free checks of the Qt window: screenshots and window timing.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    shots_parser = sub.add_parser("shots", help="render the window to PNG screenshots (light and dark, 3 sizes)")
    shots_parser.add_argument("--out", type=Path, default=None,
                              help="output folder (default models/reports/ui_shots)")
    perf_parser = sub.add_parser("perf", help="time the pipeline with and without the window (A/B phases)")
    perf_parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto", help="auto = mps when available")
    perf_parser.add_argument("--frames", type=int_range(1), default=200, help="timed frames per phase (default 200)")
    perf_parser.add_argument("--warmup", type=int_range(0), default=10, help="untimed frames per phase (default 10)")
    perf_parser.add_argument("--reps", type=int_range(1), default=3, help="A/B phase pairs (default 3)")
    perf_parser.add_argument("--fps", type=int_range(0, 240), default=0,
                             help="camera frame rate to emulate; 0 = as fast as possible (default 0)")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "shots":
        return shots(args.out if args.out is not None else config.REPORTS_DIR / "ui_shots")
    return perf(args)


if __name__ == "__main__":
    sys.exit(main())
