"""Model-free logic of archive-restore: shots, repeated frames, keyframes, colour handling and
the measurements. Everything here works on plain arrays, so it is unit-tested without a model.

The colour model (DDColor) predicts only the two chroma channels ``a, b`` of CIE Lab at
256 x 256 from the brightness of a frame. The picture keeps its own full-resolution lightness
``L``; the predicted chroma is scaled up and laid over it. Chroma is low-detail by nature, so a
256 x 256 prediction can be reused for the frames between two model runs.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

MODEL_SIZE = 256  # DDColor's fixed input and output size on Qualcomm AI Hub

# --------------------------------------------------------------------------- shots and repeats


def signature(grey: np.ndarray, width: int, height: int) -> np.ndarray:
    """A small thumbnail with zero mean and unit spread: film flicker (the whole picture
    getting brighter or darker, or flatter) changes it very little, a new picture a lot."""
    thumb = cv2.resize(grey, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (thumb - thumb.mean()) / (thumb.std() + 1e-3)


@dataclass(frozen=True)
class FrameChange:
    """How a frame relates to the previous one."""

    cut: bool = False
    """The first frame of a new shot."""
    repeat: bool = False
    """The same film frame again (telecine or a frame-rate conversion shows it twice)."""
    surge: bool = False
    """Much more change than usual in this shot: colour it now even if it is not a cut."""
    similarity: float = 1.0
    """Correlation of the 32 x 24 normalised thumbnails (1 = same layout)."""
    change: float = 0.0
    """Mean absolute difference of the 64 x 48 normalised thumbnails."""
    ratio: float | None = None
    """``change`` divided by the shot's typical change between distinct frames."""


@dataclass
class ShotDetector:
    """Finds cuts and repeated film frames from consecutive frames, causally (online).

    * **cut**: the layout of the picture is different (thumbnail correlation below
      ``cut_similarity``), or somewhat different (below ``soft_similarity``) together with a
      jump far above the shot's usual frame-to-frame change (``soft_ratio`` times it, and at
      least ``soft_change``). Thumbnails are normalised, so film flicker is not a cut.
    * **repeat**: the change is below ``repeat_ratio`` times the shot's usual change between
      distinct frames (the 75th percentile of the last ``history`` changes: with about every
      other frame a repeat, that percentile is a distinct-frame change) and below
      ``repeat_max``.
    * **surge**: change above ``surge_ratio`` times usual: a fast movement or a cut the test
      missed; the frame is coloured at once so an old colour is not laid over a new picture.

    Frames with almost no structure (a fade to black, ``flat_std``) never start a shot.
    """

    cut_similarity: float = 0.7
    soft_similarity: float = 0.85
    soft_ratio: float = 2.0
    soft_change: float = 0.4
    repeat_ratio: float = 0.4
    repeat_max: float = 0.05
    surge_ratio: float = 2.5
    flat_std: float = 4.0
    history: int = 12
    min_history: int = 4
    _previous: tuple[np.ndarray, np.ndarray, float] | None = field(default=None, repr=False)
    _changes: deque = field(default_factory=deque, repr=False)

    def reset(self) -> None:
        self._previous = None
        self._changes.clear()

    def update(self, grey: np.ndarray) -> FrameChange:
        small, medium = signature(grey, 32, 24), signature(grey, 64, 48)
        spread = float(cv2.resize(grey, (64, 48), interpolation=cv2.INTER_AREA).std())
        previous, self._previous = self._previous, (small, medium, spread)
        if previous is None:
            return FrameChange(cut=True)
        similarity = float((small * previous[0]).mean())
        change = float(np.abs(medium - previous[1]).mean())
        usual = (float(np.percentile(list(self._changes), 75))
                 if len(self._changes) >= self.min_history else None)
        ratio = change / max(usual, 1e-6) if usual is not None else None
        flat = min(spread, previous[2]) < self.flat_std
        cut = not flat and (similarity < self.cut_similarity or (
            similarity < self.soft_similarity and ratio is not None
            and ratio >= self.soft_ratio and change >= self.soft_change))
        if cut:
            self._changes.clear()
            return FrameChange(cut=True, similarity=similarity, change=change, ratio=ratio)
        repeat = (usual is not None and change < self.repeat_ratio * usual
                  and change < self.repeat_max)
        surge = ratio is not None and ratio >= self.surge_ratio
        self._changes.append(change)
        while len(self._changes) > self.history:
            self._changes.popleft()
        return FrameChange(repeat=repeat, surge=surge, similarity=similarity, change=change,
                           ratio=ratio)


@dataclass
class KeyframeScheduler:
    """Which frames go through the colour model: about ``fps`` distinct frames a second.

    The first frame of a shot is always a keyframe; a repeated frame never is (it is the
    previous picture again); otherwise a distinct frame is a keyframe once ``0.9 / fps``
    seconds have passed since the last one, or at once on a surge of change.
    """

    fps: float = 8.0
    _last: float | None = None

    def reset(self) -> None:
        self._last = None

    def is_keyframe(self, t: float, change: FrameChange) -> bool:
        if change.cut or self._last is None:
            key = True
        elif change.repeat:
            key = False
        else:
            key = change.surge or t - self._last >= 0.9 / self.fps
        if key:
            self._last = t
        return key


# --------------------------------------------------------------------------- colour (Lab)


def lightness(bgr: np.ndarray) -> np.ndarray:
    """CIE L (0-100) of a BGR uint8 image, float32, same size."""
    return cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)[:, :, 0]


def model_input(bgr: np.ndarray, size: int = MODEL_SIZE) -> np.ndarray:
    """DDColor's input: the frame's lightness as a grey RGB image, 1 x 3 x size x size, 0-1.

    From ``qai_hub_models/models/ddcolor/app.py`` (``DDColorApp.colorize``): scale to the model
    size, take L of Lab, set a = b = 0 and convert back to RGB. (Upstream scales with
    bilinear interpolation; area averaging is used here, which also averages film grain.)
    """
    small = cv2.resize(bgr.astype(np.float32) / 255.0, (size, size),
                       interpolation=cv2.INTER_AREA)
    lum = cv2.cvtColor(small, cv2.COLOR_BGR2Lab)[:, :, :1]
    lab = np.concatenate([lum, np.zeros_like(lum), np.zeros_like(lum)], axis=-1)
    rgb = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)


@dataclass(frozen=True)
class ChromaTamer:
    """Tones down the strong red and purple DDColor paints on dark clothes (a post-step in
    Lab, not from upstream).

    Per pixel, the chroma ``a, b`` is first scaled by
    ``k = clip((L - dark_l) / (full_l - dark_l), dark_scale, 1)`` (L on 0-100): pixels at or
    below ``dark_l`` keep ``dark_scale`` of their colour, from ``full_l`` up all of it, linear
    between. Then the chroma ``hypot(a, b)`` is capped at ``max_chroma``, keeping the hue.
    Dark suits lose their red; foliage, skin and light clothes, mostly below the cap, barely
    change.
    """

    enabled: bool = True
    dark_l: float = 15.0
    full_l: float = 50.0
    dark_scale: float = 0.35
    max_chroma: float = 28.0

    def __call__(self, ab: np.ndarray, lum: np.ndarray) -> np.ndarray:
        """``ab`` (h x w x 2) toned down for the lightness ``lum`` (h x w, 0-100)."""
        if not self.enabled:
            return ab
        span = max(self.full_l - self.dark_l, 1e-3)
        k = (lum.astype(np.float32) - np.float32(self.dark_l)) * np.float32(1.0 / span)
        np.clip(k, self.dark_scale, 1.0, out=k)
        a = ab[..., 0].astype(np.float32) * k
        b = ab[..., 1].astype(np.float32) * k
        # scale = cap / max(chroma, cap): 1 below the cap, so the hue never changes
        chroma = cv2.magnitude(a, b)
        np.maximum(chroma, max(self.max_chroma, 1e-6), out=chroma)
        scale = np.float32(self.max_chroma) / chroma
        return cv2.merge([a * scale, b * scale])


def compose(full_l: np.ndarray, ab: np.ndarray, tamer: ChromaTamer | None = None) -> np.ndarray:
    """BGR uint8 picture from full-resolution L and low-resolution chroma ``ab`` (h x w x 2).

    As in ``DDColorApp.colorize``, the original L is kept and only ab comes from the model;
    upstream scales ab up with nearest-neighbour, bilinear is used here (no 4-px steps).
    ``tamer``, if given, tones the chroma down at full resolution, with each pixel's own L.
    """
    height, width = full_l.shape[:2]
    if ab.shape[:2] != (height, width):
        ab = cv2.resize(ab, (width, height), interpolation=cv2.INTER_LINEAR)
    if tamer is not None:
        ab = tamer(ab, full_l)
    lab = np.concatenate([full_l[..., None], ab], axis=-1).astype(np.float32)
    bgr = cv2.cvtColor(lab, cv2.COLOR_Lab2BGR)
    return np.clip(bgr * 255.0 + 0.5, 0, 255).astype(np.uint8)


def prepare_grey_shot(bgr: np.ndarray, h: float = 7.0, low: float = 1.0,
                      high: float = 99.0) -> np.ndarray:
    """The model input for shots whose raw colour came out grey: non-local-means denoising,
    then a contrast stretch of the ``low``-``high`` percentiles to 0-255. It changes what the
    model sees, never the brightness of the output."""
    grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    grey = cv2.fastNlMeansDenoising(grey, None, h, 7, 21)
    lo, hi = np.percentile(grey, (low, high))
    stretched = (grey.astype(np.float32) - lo) * 255.0 / max(float(hi - lo), 1.0)
    return cv2.cvtColor(np.clip(stretched, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


@dataclass
class ChromaSmoother:
    """Running average of the chroma over keyframes, reset at cuts.

    ``state = (1 - w) * state + w * new`` per pixel, with ``w = strength`` where the
    lightness did not change and rising to 1 (take the new colour as it is) as the lightness
    change approaches ``motion_gate`` L units: still parts stop flickering, moving people
    are not smeared. Works on the 256 x 256 model grid.
    """

    strength: float = 0.3
    motion_gate: float = 8.0
    state: np.ndarray | None = None
    _previous_l: np.ndarray | None = None

    def reset(self) -> None:
        self.state = None
        self._previous_l = None

    def update(self, ab: np.ndarray, small_l: np.ndarray) -> np.ndarray:
        if self.state is None or self.strength >= 1.0:
            self.state = ab.astype(np.float32).copy()
        else:
            moved = np.abs(small_l - self._previous_l)[..., None]
            weight = np.clip(self.strength + (1 - self.strength) * moved / self.motion_gate,
                             self.strength, 1.0)
            self.state = (1 - weight) * self.state + weight * ab
        self._previous_l = small_l.astype(np.float32)
        return self.state


@dataclass
class GreyShotPolicy:
    """Per shot: colour from the plain frame, or from the denoised and stretched one.

    A shot starts on the plain frame. Once the median colourfulness of its last ``window``
    plain keyframes is below ``threshold`` (the shot comes out grey, not just one frame of
    it), it switches to the prepared input and stays there until the next cut: the
    preparation brings colour back to grey shots but makes colour that already works garish,
    so it is never used on a shot that did not need it, and a shot does not switch back and
    forth.
    """

    threshold: float = 8.0
    window: int = 8
    enabled: bool = True
    prepared: bool = False
    _recent: deque = field(default_factory=deque, repr=False)

    def on_cut(self) -> None:
        self.prepared = False
        self._recent.clear()

    def check(self, colourfulness_raw: float) -> bool:
        """After a plain keyframe: True if it should be redone with the prepared input."""
        if not self.enabled or self.prepared:
            return False
        self._recent.append(colourfulness_raw)
        while len(self._recent) > self.window:
            self._recent.popleft()
        if len(self._recent) == self.window and np.median(self._recent) < self.threshold:
            self.prepared = True
            return True
        return False


# --------------------------------------------------------------------------- measurements


def colourfulness(bgr: np.ndarray) -> float:
    """Hasler and Suesstrunk (2003) colourfulness M of a BGR image: 0 for grey, about 15
    "slightly", 33 "moderately", 45 "quite", 59 "highly colourful"."""
    b, g, r = (bgr[..., i].astype(np.float32) for i in range(3))
    rg = r - g
    yb = 0.5 * (r + g) - b
    return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))


def sharpness(grey: np.ndarray) -> float:
    """Variance of the Laplacian: higher = more fine detail (or more grain)."""
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def noise_sigma(grey: np.ndarray) -> float:
    """Immerkaer (1996) fast estimate of the noise standard deviation, in grey levels: a
    3 x 3 kernel that cancels smooth image structure leaves mostly the noise."""
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    height, width = grey.shape[:2]
    response = np.abs(cv2.filter2D(grey.astype(np.float64), -1, kernel))[1:-1, 1:-1]
    return float(response.sum() * np.sqrt(0.5 * np.pi) / (6 * (width - 2) * (height - 2)))


def chroma_flicker(ab: np.ndarray, previous_ab: np.ndarray, small_l: np.ndarray,
                   previous_l: np.ndarray, still: float = 3.0,
                   min_share: float = 0.05) -> float | None:
    """Mean change of chroma |delta ab| on still pixels (lightness changed by less than
    ``still`` L units) between two keyframes: the picture did not change there, so any change
    of colour is flicker. ``None`` when fewer than ``min_share`` of the pixels are still."""
    mask = np.abs(small_l - previous_l) < still
    if mask.mean() < min_share:
        return None
    return float(np.linalg.norm(ab - previous_ab, axis=-1)[mask].mean())


# --------------------------------------------------------------------------- output pictures


def wipe_position(t: float, width: int, period: float = 8.0, fixed: float | None = None,
                  reach: float = 0.42) -> int:
    """Column of the before/after divider: fixed, or sweeping across the frame and back."""
    fraction = fixed if fixed is not None else 0.5 + reach * np.sin(2 * np.pi * t / period)
    return int(round(float(np.clip(fraction, 0.0, 1.0)) * width))


def wipe(before: np.ndarray, after: np.ndarray, x: int) -> np.ndarray:
    """``before`` left of column ``x``, ``after`` right of it, with a thin white divider."""
    out = after.copy()
    out[:, :x] = before[:, :x]
    if 0 < x < out.shape[1]:
        out[:, max(0, x - 1):x + 1] = 255
    return out


def bicubic_unsharp(bgr: np.ndarray, scale: int = 4, amount: float = 0.8,
                    sigma: float = 1.5) -> np.ndarray:
    """The plain baseline for upscaling: bicubic, then an unsharp mask."""
    up = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(up, (0, 0), sigma)
    return cv2.addWeighted(up, 1 + amount, blur, -amount, 0)


def tile_upscale(rgb01: np.ndarray, run_tile, tile: int = 128, scale: int = 4,
                 pad: int = 10) -> np.ndarray:
    """Run a fixed-size upscaler (``run_tile``: tile x tile x 3 -> 4x that) over an image of
    any size in overlapping tiles; each tile keeps only its centre, so no seams show.

    The Qualcomm AI Hub export of Real-ESRGAN takes exactly 128 x 128 pixels; tiling with a
    margin follows Real-ESRGAN's own ``tile`` / ``tile_pad`` option.
    """
    height, width = rgb01.shape[:2]
    step = tile - 2 * pad
    padded = np.pad(rgb01, ((pad, tile + pad), (pad, tile + pad), (0, 0)), mode="reflect")
    out = np.zeros(((height + tile) * scale, (width + tile) * scale, 3), np.float32)
    for y in range(0, height, step):
        for x in range(0, width, step):
            result = run_tile(padded[y:y + tile, x:x + tile])
            core = result[pad * scale:(tile - pad) * scale, pad * scale:(tile - pad) * scale]
            out[y * scale:y * scale + core.shape[0], x * scale:x * scale + core.shape[1]] = core
    return out[:height * scale, :width * scale]


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """PSNR in dB of the luma of two BGR images of the same size."""
    ya = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float64)
    yb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float64)
    mse = float(np.mean((ya - yb) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def thin_out(items: list, limit: int) -> list:
    """Every other item while there are more than ``limit`` (keeps an even spread)."""
    while len(items) > limit:
        items = items[::2]
    return items


def evenly(items: list, count: int) -> list:
    """Up to ``count`` items spread evenly over ``items`` (first and last included)."""
    if len(items) <= count:
        return list(items)
    picks = np.linspace(0, len(items) - 1, count).round().astype(int)
    return [items[i] for i in picks]


def mean_or_none(values) -> float | None:
    values = [v for v in values if v is not None]
    return round(float(np.mean(values)), 3) if values else None
