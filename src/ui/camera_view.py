"""The camera canvas: the mirrored frame with the hand boxes and the current label.

CameraView fills its pane edge to edge in black and shows each Snapshot's
frame aspect-fit inside it, so the video owns the content plane with no card
around it. Hand states differ by shape as well as color:

  selected  the signing hand: solid 3 px outline in the system accent color,
            with the label capsule ("A 91%") at its top-left;
  held      the signing hand while briefly lost (grace frames): dashed 2 px
            accent outline, same capsule;
  other     any other hand: thin white outline at 55 % opacity over a faint
            dark edge, so it also shows on bright frames.

With no hand in view a "No hand → NOTHING" capsule sits at the video's
top-left. Capsules are white text on 60 % black, at least 5.7:1 over any
frame. The HUD values go to the status bar through hud_text.

The view has three layers, so that the GUI thread holds Python's GIL as
little as possible while the camera worker runs: the black background, filled
by Qt; a QLabel that holds the frame and that Qt scales smoothly into
fit_rect in C++; and a transparent overlay that paints the boxes and
capsules in Python.

fit_rect, overlay_boxes, label_text and hud_text are pure helpers.
"""

import time
from dataclasses import dataclass

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPalette, QPen, QPixmap
from PySide6.QtWidgets import QLabel, QSizePolicy, QWidget

from src.tracking import Detection
from src.ui.guide import system_font

WAITING_TEXT = "Waiting for the camera…"
NO_HAND_TEXT = "No hand → NOTHING"
BOX_RADIUS = 8
CAPSULE_HEIGHT = 28
CAPSULE_PADDING = 10  # left and right of the capsule text
CAPSULE_GAP = 6  # between a box's top edge and its capsule
NO_HAND_INSET = 16
CAPSULE_FILL = QColor(0, 0, 0, 153)  # 60 % black
OTHER_COLOR = QColor(255, 255, 255, 140)  # 55 % white
OTHER_EDGE = QColor(0, 0, 0, 77)  # 30 % black under the white line, so it shows on bright frames too
WAITING_COLOR = QColor(255, 255, 255, 153)  # 60 % white


def fit_rect(frame_w, frame_h, w, h):
    """The largest rect with the frame's aspect ratio that fits a ``w`` x ``h`` view, centered (QRectF)."""
    scale = min(w / frame_w, h / frame_h)
    fw, fh = frame_w * scale, frame_h * scale
    return QRectF((w - fw) / 2, (h - fh) / 2, fw, fh)


@dataclass(frozen=True)
class OverlayBox:
    """One box to draw: kind is 'selected', 'held' or 'other'; label is the capsule text or None."""

    kind: str
    box: Detection
    label: str | None


def label_text(result):
    """The capsule text for the signing hand, e.g. 'A 91%' (label and smoothed confidence)."""
    return f"{result.label} {result.conf:.0%}"


def overlay_boxes(result):
    """The boxes of a FrameResult, other hands first; [] when no hand is selected.

    The signing hand uses sel.box, the smoothed box, as the OpenCV window did.
    """
    sel = result.selection
    if sel is None:
        return []
    others = [OverlayBox("other", det, None) for det in sel.others]
    return others + [OverlayBox("held" if sel.held else "selected", sel.box, label_text(result))]


def hud_text(hud):
    """The status-bar line: 'FPS 27.5 · Detector 11.2 ms · Classifier 4.3 ms · MPS' ('Classifier –' with no hand)."""
    cls = "–" if hud["cls_ms"] is None else f"{hud['cls_ms']:.1f} ms"
    return f"FPS {hud['fps']:.1f} · Detector {hud['det_ms']:.1f} ms · Classifier {cls} · {hud['device'].upper()}"


class _Overlay(QWidget):
    """The transparent top layer of a CameraView; its paint is the only per-frame Python painting."""

    def __init__(self, view):
        super().__init__(view)
        self._view = view
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def paintEvent(self, event):
        self._view._paint_overlay(self)


class CameraView(QWidget):
    """Shows the newest Snapshot: frame, hand boxes, label capsule or the no-hand capsule.

    The frame sits in a QLabel with scaled contents placed on fit_rect, so
    Qt scales it smoothly in C++ without Python's GIL; drawing it with
    QPainter.drawImage in a Python paintEvent held the GIL for about 2 ms per
    frame at Retina size and slowed the camera worker. A transparent overlay
    on top paints the boxes and capsules.

    ``snapshot`` is the snapshot on screen (None until the first one).
    frame_painted(ms) fires the first time each snapshot is painted, with the
    milliseconds from its camera read to the end of that paint.
    """

    frame_painted = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.snapshot = None
        self._painted = None
        self._frame_size = None
        self.setAccessibleName("Camera")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        palette = self.palette()
        palette.setColor(QPalette.ColorRole.Window, Qt.GlobalColor.black)
        self.setPalette(palette)
        self.setAutoFillBackground(True)  # the black around the video, filled by Qt

        self._video = QLabel(self)
        self._video.setScaledContents(True)  # Qt scales the frame smoothly, in C++
        self._video.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)  # the frame covers the whole label
        self._video.hide()  # until the first frame
        self._overlay = _Overlay(self)

        self._waiting_font = system_font(self, 15)
        self._label_font = system_font(self, 15, QFont.Weight.DemiBold)
        self._label_font.setFeature(QFont.Tag("tnum"), 1)  # steady capsule width as the percentage changes
        self._status_font = system_font(self, 13)
        self._layout()

    def sizeHint(self):
        return QSize(960, 540)

    def minimumSizeHint(self):
        return QSize(320, 180)

    def video_rect(self):
        """Where the frame is shown, in view coordinates: fit_rect rounded to whole points."""
        return self._video.geometry()

    def _layout(self):
        self._overlay.setGeometry(self.rect())
        if self._frame_size is not None:
            self._video.setGeometry(fit_rect(*self._frame_size, self.width(), self.height()).toRect())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._layout()

    def set_snapshot(self, snapshot):
        """Show ``snapshot``: its frame and, on the next paint, its boxes and capsules."""
        self.snapshot = snapshot
        image = snapshot.image
        self._video.setPixmap(QPixmap.fromImage(image))
        size = (image.width(), image.height())
        if size != self._frame_size:
            self._frame_size = size
            self._layout()
            self._video.show()
        self._overlay.update()

    def _pen(self, kind):
        if kind == "other":
            pen = QPen(OTHER_COLOR, 1.5)
        else:
            pen = QPen(self.palette().color(QPalette.ColorRole.Accent), 3 if kind == "selected" else 2)
            if kind == "held":
                pen.setStyle(Qt.PenStyle.DashLine)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        return pen

    @staticmethod
    def _capsule(painter, x, y, text, font):
        """A fully rounded 60 % black capsule at (x, y) with ``text`` in white."""
        width = QFontMetricsF(font).horizontalAdvance(text) + 2 * CAPSULE_PADDING
        rect = QRectF(x, y, width, CAPSULE_HEIGHT)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(CAPSULE_FILL)
        painter.drawRoundedRect(rect, CAPSULE_HEIGHT / 2, CAPSULE_HEIGHT / 2)
        painter.setFont(font)
        painter.setPen(Qt.GlobalColor.white)
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    def _label(self, painter, box_rect, text, video):
        """The label capsule above the box's top-left, or just inside its top edge when there is no room above."""
        width = QFontMetricsF(self._label_font).horizontalAdvance(text) + 2 * CAPSULE_PADDING
        x = max(video.left(), min(box_rect.left(), video.right() - width))
        y = box_rect.top() - CAPSULE_GAP - CAPSULE_HEIGHT
        if y < video.top():
            y = box_rect.top() + CAPSULE_GAP
        self._capsule(painter, x, y, text, self._label_font)

    def _paint_overlay(self, widget):
        """Paint the waiting text, or the boxes and capsules of the current snapshot, onto the overlay."""
        painter = QPainter(widget)
        snapshot = self.snapshot
        if snapshot is None:
            painter.setFont(self._waiting_font)
            painter.setPen(WAITING_COLOR)
            painter.drawText(widget.rect(), Qt.AlignmentFlag.AlignCenter, WAITING_TEXT)
            painter.end()
            return

        image = snapshot.image
        video = QRectF(self.video_rect())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setClipRect(video)
        sx, sy = video.width() / image.width(), video.height() / image.height()
        labels = []
        for item in overlay_boxes(snapshot.result):
            b = item.box
            rect = QRectF(video.left() + b.x1 * sx, video.top() + b.y1 * sy, (b.x2 - b.x1) * sx, (b.y2 - b.y1) * sy)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            if item.kind == "other":
                painter.setPen(QPen(OTHER_EDGE, 3.5))
                painter.drawRoundedRect(rect, BOX_RADIUS, BOX_RADIUS)
            painter.setPen(self._pen(item.kind))
            painter.drawRoundedRect(rect, BOX_RADIUS, BOX_RADIUS)
            if item.label is not None:
                labels.append((rect, item.label))
        for rect, text in labels:
            self._label(painter, rect, text, video)
        if snapshot.result.selection is None:
            self._capsule(painter, video.left() + NO_HAND_INSET, video.top() + NO_HAND_INSET, NO_HAND_TEXT,
                          self._status_font)
        painter.end()

        if snapshot is not self._painted:
            self._painted = snapshot
            self.frame_painted.emit((time.perf_counter() - snapshot.read_at) * 1000)
