"""Model-free logic of the action recogniser: sampling, crops, smoothing and segments.

Nothing here loads a network. The pipeline feeds it frames, tracked boxes and the class
probabilities of each window; the tests feed it synthetic ones.

Where a step copies the reference preprocessing of the Qualcomm AI Hub model, the comment
names the file in ``github.com/qualcomm/ai-hub-models`` (BSD-3-Clause) it was rewritten from.
"""

from __future__ import annotations

import zlib
from collections import Counter, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

SCENE = "scene"
"""Subject name of a window classified on the whole frame (nobody tracked, or ``mode: frame``)."""

Box = tuple[float, float, float, float]


# ------------------------------------------------------------------ temporal sampling


class Resampler:
    """Picks the frames of a ``source_fps`` video that make up a ``target_fps`` sequence.

    Rewritten from ``read_video_at_fps`` in ``src/qai_hub_models/datasets/kinetics400/
    video_utils.py``: the output frame ``n`` is source frame ``round(n * source_fps /
    target_fps)``, and a source within 0.5 fps of the target is used as it is. That function
    works on a whole decoded video; this one decides frame by frame, so it also runs on a
    live source. :meth:`take` returns how many output frames source frame ``index`` fills:
    0 (skipped), 1, or more when the source is slower than the target (or a live source
    skipped frames), in which case the frame is repeated, as the reference does.
    """

    def __init__(self, source_fps: float, target_fps: float) -> None:
        if source_fps <= 0 or target_fps <= 0:
            raise ValueError("frame rates must be positive")
        self.step = 1.0 if abs(source_fps - target_fps) < 0.5 else source_fps / target_fps
        self.next = 0
        """Index of the next output frame to fill."""

    def source_index(self, n: int) -> int:
        return int(np.floor(n * self.step + 0.5))

    def take(self, index: int) -> int:
        count = 0
        while self.source_index(self.next) <= index:
            self.next += 1
            count += 1
        return count


# ------------------------------------------------------------------ scene cuts and shots


def grey_thumbnail(frame: np.ndarray, size: tuple[int, int] = (64, 36)) -> np.ndarray:
    """A small grey copy of a BGR frame, what :class:`SceneCutDetector` compares."""
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return cv2.resize(grey, size, interpolation=cv2.INTER_AREA)


class SceneCutDetector:
    """Spots the hard cuts of an edited video, so a person in the new shot gets a new id.

    Copied from ``SceneCutDetector`` in ``projects/hand-gestures/logic.py`` of this
    repository. Feed it a small grey copy of every frame (:func:`grey_thumbnail`, 64 x 36); a
    cut is a mean absolute difference to the previous one above ``threshold`` grey levels
    (0-255). ``threshold=None`` switches it off.
    """

    def __init__(self, threshold: float | None = 20.0) -> None:
        self.threshold = threshold
        self.previous: np.ndarray | None = None

    def update(self, small_grey: np.ndarray) -> bool:
        current = np.asarray(small_grey, dtype=np.float32)
        previous, self.previous = self.previous, current
        if self.threshold is None or previous is None or previous.shape != current.shape:
            return False
        return float(np.mean(np.abs(current - previous))) > self.threshold


class ShotIds:
    """Track ids that stay unique over a video whose tracker restarts at every cut.

    ByteTrack numbers its tracks from 0 again after a reset; :meth:`map` shifts the ids of the
    current shot past every id handed out before, so ``#0`` of the first shot and the first
    person of the second shot never share a number.
    """

    def __init__(self) -> None:
        self.offset = 0
        self.next = 0
        """Smallest id not handed out yet."""

    def new_shot(self) -> None:
        self.offset = self.next

    def map(self, raw_id: int) -> int:
        track_id = int(raw_id) + self.offset
        self.next = max(self.next, track_id + 1)
        return track_id


def shot_frames(shots: Sequence[int], shot: int) -> list[int]:
    """Which frame of a window to use at each position for a subject of ``shot``.

    A frame of the shot is used as it is; a frame of another shot is replaced by the nearest
    frame of ``shot`` (the first one before the shot starts, the last one after it ends), so a
    clip never mixes two shots. ``shots`` holds the shot number of each frame of the window.
    """
    own = [i for i, s in enumerate(shots) if s == shot]
    if not own:
        raise ValueError(f"shot {shot} has no frame in this window")
    return [i if shots[i] == shot else min(own, key=lambda j: (abs(j - i), j))
            for i in range(len(shots))]


def main_shot(shots: Sequence[int]) -> int:
    """The shot with most frames in a window (the later one on a tie): the shot a
    whole-frame clip is taken from."""
    counts = Counter(shots)
    return max(counts, key=lambda s: (counts[s], s))


# ------------------------------------------------------------------ spatial views


def resize_centre_crop(frame: np.ndarray, resize_wh: tuple[int, int] = (171, 128),
                       crop: int = 112) -> np.ndarray:
    """The reference whole-frame view: resize to 171x128, then take the central 112x112.

    Rewritten from ``preprocess_video_kinetics_400`` (``resize`` is bilinear without
    antialiasing, ``crop`` starts at ``round((h - 112) / 2)``) in ``video_utils.py``. The
    frame is resized to 171x128 whatever its shape, as the reference does.
    """
    width, height = resize_wh
    image = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
    top, left = round((height - crop) / 2), round((width - crop) / 2)
    return image[top:top + crop, left:left + crop]


def union_box(boxes: Iterable[Sequence[float]]) -> Box:
    """Smallest box holding every box (``x1, y1, x2, y2``)."""
    array = np.asarray(list(boxes), dtype=float).reshape(-1, 4)
    if len(array) == 0:
        raise ValueError("no boxes")
    return (float(array[:, 0].min()), float(array[:, 1].min()),
            float(array[:, 2].max()), float(array[:, 3].max()))


def square_box(box: Sequence[float], margin: float = 0.1) -> Box:
    """Square around the centre of ``box``, its side the longer side plus ``margin`` of it on
    each side (0.1 -> 1.2 x the longer side)."""
    x1, y1, x2, y2 = (float(v) for v in box)
    side = max(x2 - x1, y2 - y1, 1.0) * (1.0 + 2.0 * margin)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2


def crop_square(frame: np.ndarray, box: Sequence[float], size: int = 112) -> np.ndarray:
    """Cut ``box`` (square) out of ``frame`` and resize it to ``size`` x ``size``.

    Parts of the box outside the frame are black, so the person keeps their proportions.
    """
    height, width = frame.shape[:2]
    x1, y1, x2, _ = box
    side = max(1, int(round(x2 - x1)))
    left, top = int(round(x1)), int(round(y1))
    canvas = np.zeros((side, side, *frame.shape[2:]), dtype=frame.dtype)
    xa, ya = max(left, 0), max(top, 0)
    xb, yb = min(left + side, width), min(top + side, height)
    if xb > xa and yb > ya:
        canvas[ya - top:yb - top, xa - left:xb - left] = frame[ya:yb, xa:xb]
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def person_boxes(samples: Sequence[Mapping[int, Sequence[float]]], min_samples: int,
                 margin: float = 0.1) -> dict[int, Box]:
    """Square crop box per track for one window.

    ``samples`` holds, for each frame of the window, ``{track_id: box}``. A track seen in at
    least ``min_samples`` of them gets the square around the union of its boxes, so the crop
    holds still over the window and the motion stays in it.
    """
    seen: dict[int, list[Sequence[float]]] = {}
    for boxes in samples:
        for track_id, box in boxes.items():
            seen.setdefault(int(track_id), []).append(box)
    return {track_id: square_box(union_box(boxes), margin)
            for track_id, boxes in sorted(seen.items()) if len(boxes) >= min_samples}


def to_model_input(clip_bgr: np.ndarray) -> np.ndarray:
    """``(T, H, W, 3)`` uint8 BGR -> ``(1, 3, T, H, W)`` float32 RGB in 0-1.

    The ONNX model subtracts the Kinetics mean and divides by the std itself
    (``KineticsClassifier.forward`` in ``src/qai_hub_models/models/templates/
    video_classifier/model.py``), so only the 0-1 scaling of ``normalize`` in
    ``video_utils.py`` is done here.
    """
    clip = np.asarray(clip_bgr)
    if clip.ndim != 4 or clip.shape[-1] != 3:
        raise ValueError(f"expected (T, H, W, 3), got {clip.shape}")
    rgb = clip[..., ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(3, 0, 1, 2)[None])


# ------------------------------------------------------------------ results and smoothing


def top_k(probabilities: Sequence[float], labels: Sequence[str], k: int = 5
          ) -> list[tuple[str, float]]:
    """The ``k`` most probable labels with their probabilities, best first."""
    probs = np.asarray(probabilities, dtype=float)
    if len(probs) != len(labels):
        raise ValueError(f"{len(probs)} probabilities for {len(labels)} labels")
    order = np.argsort(-probs, kind="stable")[:k]
    return [(labels[i], float(probs[i])) for i in order]


@dataclass(frozen=True)
class WindowResult:
    """One classified window of one subject (a tracked person, or the whole frame)."""

    window: int
    """Window number: windows are classified every ``hop`` sampled frames."""
    subject: str
    """``"#<track id>"`` for a person, :data:`SCENE` for the whole frame."""
    start_s: float
    mid_s: float
    end_s: float
    top: tuple[tuple[str, float], ...]
    """Top labels with probabilities, best first."""
    box: Box | None = None
    """Crop box in frame pixels (``None`` for the whole frame)."""
    shot: int = 0
    """Shot the clip was taken from: the number of scene cuts before it."""

    @property
    def label(self) -> str:
        return self.top[0][0]

    @property
    def probability(self) -> float:
        return self.top[0][1]

    def probability_of(self, label: str) -> float:
        return next((p for name, p in self.top if name == label), 0.0)


def majority_vote(results: Sequence[WindowResult]) -> str:
    """The top-1 label most windows agree on; a tie goes to the label with the larger summed
    probability over those windows (then to the most recent window's label)."""
    if not results:
        raise ValueError("no windows to vote on")
    votes = Counter(result.label for result in results)
    best = max(votes.values())
    tied = [label for label, count in votes.items() if count == best]
    if len(tied) == 1:
        return tied[0]
    score = {label: sum(r.probability_of(label) for r in results) for label in tied}
    top_score = max(score.values())
    for result in reversed(results):  # most recent first among equal scores
        if result.label in tied and np.isclose(score[result.label], top_score):
            return result.label
    return tied[0]  # unreachable: some tied label always has the top score


def vote_span(window: int, smoothing: int) -> tuple[int, int]:
    """Windows ``[first, last]`` voted on for ``window``: centred, ``smoothing`` long (3 ->
    the window before, itself and the one after; 2 -> itself and the one after)."""
    if smoothing < 1:
        raise ValueError("smoothing must be at least 1 window")
    return window - (smoothing - 1) // 2, window + smoothing // 2


def label_colour(label: str) -> tuple[int, int, int]:
    """A stable, saturated BGR colour per label (the same label always gets the same one)."""
    hue = zlib.crc32(label.encode("utf-8")) % 180
    hsv = np.array([[[hue, 200, 230]]], dtype=np.uint8)
    blue, green, red = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(blue), int(green), int(red)


def muted_colour(colour: Sequence[int], keep: float = 0.3,
                 grey: int = 105) -> tuple[int, int, int]:
    """``colour`` mostly turned to a mid grey: the colour of an unsure label."""
    return tuple(int(round(keep * c + (1 - keep) * grey)) for c in colour)


def is_unsure(probability: float, unsure_below: float) -> bool:
    """A smoothed label is unsure when its mean probability is below ``unsure_below``."""
    return probability < unsure_below


def label_text(label: str, probability: float, unsure: bool) -> str:
    """How a label reads on the video: ``"? long jump 29%"`` when unsure, else the label."""
    return f"? {label} {probability * 100:.0f}%" if unsure else label


@dataclass
class Segment:
    subject: str
    label: str
    start_s: float
    end_s: float
    windows: int
    mean_probability: float
    """Mean probability of ``label`` over the segment's windows."""
    shot: int = 0
    unsure: bool = False
    """``mean_probability`` is below the timeline's ``unsure_below``."""
    window_ids: list[int] = field(default_factory=list, repr=False)

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    def row(self) -> dict:
        return {"subject": self.subject, "shot": self.shot, "label": self.label,
                "unsure": self.unsure,
                "start_s": round(self.start_s, 2), "end_s": round(self.end_s, 2),
                "duration_s": round(self.duration_s, 2), "windows": self.windows,
                "mean_prob": round(self.mean_probability, 3)}


@dataclass
class ActionTimeline:
    """Every subject's classified windows, their smoothed labels and the segments.

    The smoothed label of a window is the majority vote over ``smoothing`` windows of the
    same subject centred on it (see :func:`vote_span`); a window whose neighbours are missing
    (the person was not tracked then, or the video starts or ends) votes with the ones there
    are. A label is therefore final once the window ``smoothing // 2`` after it is in:
    :meth:`latest` gives the newest final label, which is what the video shows.

    A segment is a run of consecutive windows of one subject with the same smoothed label.
    Two neighbouring windows share the time between their centres half and half; at either
    end of a run of windows a segment reaches half a hop beyond the centre. So the segments
    of a subject tile its time without gaps or overlaps.

    Scene cuts (:meth:`add_cut`) split everything by shot: only windows of the same shot
    vote together, a segment never spans a cut, and it is clipped to its shot's time. A
    segment whose mean probability is below ``unsure_below`` is marked ``unsure``.
    """

    hop_s: float
    smoothing: int = 3
    unsure_below: float = 0.0
    results: dict[str, list[WindowResult]] = field(default_factory=dict)
    last_window: int = -1
    cuts_s: list[float] = field(default_factory=list)
    """Times of the scene cuts so far; shot ``k`` runs from cut ``k - 1`` to cut ``k``."""

    def add(self, result: WindowResult) -> None:
        history = self.results.setdefault(result.subject, [])
        if history and result.window <= history[-1].window:
            raise ValueError("windows of a subject must be added in order")
        history.append(result)
        self.last_window = max(self.last_window, result.window)

    def end_window(self, window: int) -> None:
        """Record that ``window`` has been classified (even if no subject was in it)."""
        self.last_window = max(self.last_window, window)

    def add_cut(self, time_s: float) -> None:
        """A scene cut at ``time_s``: windows added from now on belong to the next shot."""
        self.cuts_s.append(float(time_s))

    def shot_span(self, shot: int) -> tuple[float, float]:
        """Start and end of ``shot`` (the end is infinite until the next cut is known)."""
        start = self.cuts_s[shot - 1] if 0 < shot <= len(self.cuts_s) else 0.0
        end = self.cuts_s[shot] if shot < len(self.cuts_s) else float("inf")
        return start, end

    def _neighbours(self, subject: str, window: int) -> list[WindowResult]:
        first, last = vote_span(window, self.smoothing)
        history = self.results.get(subject, [])
        shot = next((r.shot for r in history if r.window == window), None)
        return [r for r in history if first <= r.window <= last and r.shot == shot]

    def smoothed(self, subject: str, window: int) -> str | None:
        """Smoothed label of ``subject`` at ``window`` (``None`` if it was not classified)."""
        if not any(r.window == window for r in self.results.get(subject, [])):
            return None
        return majority_vote(self._neighbours(subject, window))

    def is_final(self, window: int) -> bool:
        return vote_span(window, self.smoothing)[1] <= self.last_window

    def latest(self, subject: str) -> tuple[WindowResult, str] | None:
        """The newest window of ``subject`` whose smoothed label is final, with that label."""
        for result in reversed(self.results.get(subject, [])):
            if self.is_final(result.window):
                return result, majority_vote(self._neighbours(subject, result.window))
        return None

    def newest(self, subject: str) -> WindowResult | None:
        history = self.results.get(subject)
        return history[-1] if history else None

    def subjects(self) -> list[str]:
        return list(self.results)

    def segments(self, final_only: bool = False) -> list[Segment]:
        """All segments, by subject in order of appearance, then by time.

        ``final_only`` leaves out windows whose label could still change (for drawing while
        the video plays); at the end of a video every label is final.
        """
        segments: list[Segment] = []
        half = self.hop_s / 2

        def close(segment: Segment, probabilities: list[float]) -> None:
            segment.mean_probability = float(np.mean(probabilities))
            segment.unsure = is_unsure(segment.mean_probability, self.unsure_below)
            segments.append(segment)

        for subject, history in self.results.items():
            current: Segment | None = None
            probabilities: list[float] = []
            for i, result in enumerate(history):
                if final_only and not self.is_final(result.window):
                    break
                before = history[i - 1] if i > 0 else None
                after = history[i + 1] if i + 1 < len(history) else None
                adjacent_before = (before is not None and before.window == result.window - 1
                                   and before.shot == result.shot)
                adjacent_after = (after is not None and after.window == result.window + 1
                                  and after.shot == result.shot)
                start = ((before.mid_s + result.mid_s) / 2 if adjacent_before
                         else max(0.0, result.mid_s - half))
                end = (result.mid_s + after.mid_s) / 2 if adjacent_after else result.mid_s + half
                low, high = self.shot_span(result.shot)
                start, end = min(max(start, low), high), min(max(end, low), high)
                label = majority_vote(self._neighbours(subject, result.window))
                if current is not None and current.label == label and adjacent_before:
                    current.end_s = end
                    current.windows += 1
                else:
                    if current is not None:
                        close(current, probabilities)
                    current = Segment(subject, label, start, end, 1, 0.0, result.shot)
                    probabilities = []
                current.window_ids.append(result.window)
                probabilities.append(result.probability_of(label))
            if current is not None:
                close(current, probabilities)
        return segments

    def window_rows(self, k: int = 5) -> list[dict]:
        """One row per subject and window: times, top-``k`` labels, the smoothed label and
        the crop (frame pixels; empty for the whole frame)."""
        unsure = {(s.subject, w): s.unsure for s in self.segments() for w in s.window_ids}
        rows = []
        for result in sorted((r for h in self.results.values() for r in h),
                             key=lambda r: (r.window, r.subject != SCENE, r.subject)):
            row = {"time_s": round(result.mid_s, 2), "window": result.window,
                   "subject": result.subject, "shot": result.shot,
                   "start_s": round(result.start_s, 2), "end_s": round(result.end_s, 2)}
            for rank in range(k):
                name, prob = result.top[rank] if rank < len(result.top) else ("", 0.0)
                row[f"label_{rank + 1}"] = name
                row[f"prob_{rank + 1}"] = round(prob, 4)
            row["smoothed"] = self.smoothed(result.subject, result.window)
            row["unsure"] = unsure[(result.subject, result.window)]
            for name, value in zip(("crop_x1", "crop_y1", "crop_x2", "crop_y2"),
                                   result.box or ("",) * 4, strict=True):
                row[name] = value
            rows.append(row)
        return rows


def subject_spans(segments: Iterable[Segment]) -> dict[str, tuple[float, float]]:
    """First start and last end of each subject's segments, in order of appearance."""
    spans: dict[str, tuple[float, float]] = {}
    for segment in segments:
        start, end = spans.get(segment.subject, (segment.start_s, segment.end_s))
        spans[segment.subject] = (min(start, segment.start_s), max(end, segment.end_s))
    return spans


def pack_rows(spans: Mapping[str, tuple[float, float]], max_rows: int) -> list[list[str]]:
    """Timeline rows: subjects never seen at the same time share a row.

    ``spans`` maps each subject to its ``(start, end)`` time. When more than ``max_rows`` rows
    would be needed, the most recently seen subjects are kept. The kept subjects are then
    placed by start time, each in the first row free at that time (which needs no more rows
    than the most subjects seen at once), so a subject keeps its row as the video plays.
    """
    def overlaps(a: tuple[float, float], b: tuple[float, float]) -> bool:
        return a[0] < b[1] - 1e-6 and b[0] < a[1] - 1e-6

    def first_fit(subjects: Iterable[str], limit: int) -> list[list[str]]:
        rows: list[list[str]] = []
        for subject in subjects:
            row = next((r for r in rows if not any(overlaps(spans[subject], spans[o])
                                                   for o in r)), None)
            if row is not None:
                row.append(subject)
            elif len(rows) < limit:
                rows.append([subject])
        return rows

    order = list(spans)
    recent = sorted(order, key=lambda s: (-spans[s][1], -order.index(s)))
    kept = {s for row in first_fit(recent, max_rows) for s in row}
    by_start = sorted(kept, key=lambda s: (spans[s][0], order.index(s)))
    return first_fit(by_start, max_rows)


def main_labels(segments: Iterable[Segment]) -> dict[str, dict]:
    """Per subject: the label held longest, its share of the subject's time, and its span."""
    per_subject: dict[str, Counter] = {}
    spans: dict[str, list[float]] = {}
    for segment in segments:
        per_subject.setdefault(segment.subject, Counter())[segment.label] += segment.duration_s
        span = spans.setdefault(segment.subject, [segment.start_s, segment.end_s])
        span[0], span[1] = min(span[0], segment.start_s), max(span[1], segment.end_s)
    out = {}
    for subject, durations in per_subject.items():
        label, seconds = durations.most_common(1)[0]
        total = sum(durations.values())
        out[subject] = {"main_label": label, "main_share": round(seconds / total, 3) if total
                        else 0.0, "first_s": round(spans[subject][0], 2),
                        "last_s": round(spans[subject][1], 2),
                        "labels": len(durations)}
    return out


class SampleBuffer:
    """The last ``size`` sampled frames with the tracked boxes seen on each."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.frames: deque[np.ndarray] = deque(maxlen=size)
        self.boxes: deque[dict[int, Box]] = deque(maxlen=size)
        self.times: deque[float] = deque(maxlen=size)
        self.shots: deque[int] = deque(maxlen=size)
        self.count = 0
        """Samples added so far (including those that fell out of the buffer)."""

    def add(self, frame: np.ndarray, boxes: Mapping[int, Sequence[float]], time_s: float,
            repeat: int = 1, shot: int = 0) -> None:
        for _ in range(repeat):
            self.frames.append(frame)
            self.boxes.append({int(k): tuple(float(v) for v in box) for k, box in boxes.items()})
            self.times.append(time_s)
            self.shots.append(shot)
            self.count += 1

    def shot_of(self, track_id: int) -> int | None:
        """Shot of the first frame of the window that holds ``track_id``."""
        return next((shot for boxes, shot in zip(self.boxes, self.shots, strict=True)
                     if track_id in boxes), None)

    @property
    def full(self) -> bool:
        return len(self.frames) == self.size
