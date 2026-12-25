"""Archive restore: colourise black-and-white film shot by shot, with a before/after wipe.

Per frame: find cuts and repeated film frames (:class:`logic.ShotDetector`); colour about
eight distinct frames a second with DDColor (:class:`models.Colouriser`) and reuse that colour
on the frames between, over each frame's own full-resolution lightness; redo a shot whose
colour comes out grey from a denoised, contrast-stretched copy; smooth the chroma over time
where the picture is still; tone the colour down on dark pixels and cap it (DDColor paints dark
clothes red and purple). Writes the wipe video, the clean colour video, a per-frame table
(sharpness, noise, flicker, colourfulness, grey flag), a contact sheet and, on request,
upscaled stills next to a bicubic baseline.

The colours are the model's guess. Nothing in a black-and-white frame records the colours of
the scene, so they are invented, not recovered.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from logic import (
    MODEL_SIZE,
    ChromaSmoother,
    ChromaTamer,
    GreyShotPolicy,
    KeyframeScheduler,
    ShotDetector,
    bicubic_unsharp,
    chroma_flicker,
    colourfulness,
    compose,
    evenly,
    lightness,
    mean_or_none,
    noise_sigma,
    prepare_grey_shot,
    psnr,
    sharpness,
    thin_out,
    wipe,
    wipe_position,
)
from pydantic import Field
from review_page import KEEP, check_decisions, given_for, strength_of
from review_page import write as write_page

from core.annotate import FONT, draw_panel, text_scale
from core.config import ConfigPath, ModelConfig, ProjectConfig, StrictModel
from core.review_table import LayerClip, ReviewPage, load_review
from core.runner import write_table
from core.video import VideoInfo, VideoWriter

# --------------------------------------------------------------------------- configuration


class ShotsConfig(StrictModel):
    cut_similarity: float = Field(0.7, ge=-1.0, le=1.0)
    soft_similarity: float = Field(0.85, ge=-1.0, le=1.0)
    soft_ratio: float = Field(2.0, gt=0)
    soft_change: float = Field(0.4, ge=0)
    repeat_ratio: float = Field(0.4, ge=0)
    repeat_max: float = Field(0.05, ge=0)
    surge_ratio: float = Field(2.5, gt=0)


class ColourConfig(StrictModel):
    keyframe_fps: float = Field(8.0, gt=0)
    """Distinct frames per second that go through the colour model."""
    smoothing: float = Field(0.3, gt=0, le=1.0)
    """Weight of a new keyframe's colour on still pixels (1 = no smoothing)."""
    motion_gate: float = Field(8.0, gt=0)
    """Lightness change (L units, 0-100) at which a pixel takes the new colour as it is."""
    grey_threshold: float = Field(8.0, ge=0)
    """Colourfulness below which a keyframe's colour counts as grey."""
    grey_window: int = Field(8, ge=1)
    """A shot is grey when the median of its last this many plain keyframes is grey."""
    rescue_grey: bool = True
    """Redo shots whose colour comes out grey from a denoised, contrast-stretched copy."""
    denoise_h: float = Field(7.0, ge=0)
    stretch_low: float = Field(1.0, ge=0, le=50)
    stretch_high: float = Field(99.0, ge=50, le=100)


class TameConfig(StrictModel):
    """Tone down the colour on dark pixels, then cap the chroma (:class:`logic.ChromaTamer`)."""

    enabled: bool = True
    dark_l: float = Field(15.0, ge=0, le=100)
    """At or below this lightness (L, 0-100) a pixel keeps ``dark_scale`` of its colour..."""
    full_l: float = Field(50.0, ge=0, le=100)
    """... from this lightness up all of it, linear between."""
    dark_scale: float = Field(0.35, ge=0, le=1)
    max_chroma: float = Field(28.0, gt=0)
    """Cap of the chroma hypot(a, b), in Lab units; the hue is kept."""


class OutputConfig(StrictModel):
    wipe_period: float = Field(8.0, gt=0)
    """Seconds for the divider to sweep across and back."""
    wipe_position: float | None = Field(None, ge=0, le=1)
    """A fixed divider position (fraction of the width) instead of the sweep."""
    show_panel: bool = True
    colour_video: bool = True
    """Also write ``<stem>_colour.mp4``, the colour result without the wipe or labels."""
    sheet_frames: int = Field(12, ge=1, le=48)


class UpscaleConfig(StrictModel):
    enabled: bool = False
    weights: str = "real_esrgan_general_x4v3"
    stills: int = Field(3, ge=1, le=12)
    crop: float = Field(0.25, gt=0, le=1)
    """Side of the comparison crop as a fraction of the frame."""


class ArchiveRestoreConfig(ProjectConfig):
    model: ModelConfig = Field(default_factory=lambda: ModelConfig(
        backend="qaihub", weights="ddcolor", device="cpu"))
    shots: ShotsConfig = Field(default_factory=ShotsConfig)
    colour: ColourConfig = Field(default_factory=ColourConfig)
    tame: TameConfig = Field(default_factory=TameConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    upscale: UpscaleConfig = Field(default_factory=UpscaleConfig)
    decisions: ConfigPath | None = None
    """A review saved from the decision table: what to do with each shot."""
    softer: float = Field(0.5, ge=0, le=1)
    """Share of the colour that is left in a shot decided to be softer."""
    page: ReviewPage | None = None
    """Also write the decision table, ``<stem>_review.html`` (``review_page.py``)."""


# --------------------------------------------------------------------------- state


@dataclass
class Shot:
    index: int
    start_frame: int
    start_s: float
    end_frame: int = 0
    end_s: float = 0.0
    frames: int = 0
    repeats: int = 0
    keyframes: int = 0
    prepared_from_s: float | None = None
    colourfulness: list[float] = field(default_factory=list)
    flicker_raw: list[float] = field(default_factory=list)
    flicker_smoothed: list[float] = field(default_factory=list)
    decision: str = ""
    strength: float = 1.0
    """Share of the colour that is shown (a decision of the review)."""

    def tone(self, tamer: ChromaTamer):
        """The tame step, then what was decided about this shot."""
        if self.strength == 1:
            return tamer
        return lambda ab, lum: tamer(ab, lum) * np.float32(self.strength)

    def row(self) -> dict:
        return {
            "shot": self.index,
            "start_s": round(self.start_s, 2),
            "end_s": round(self.end_s, 2),
            "frames": self.frames,
            "distinct": self.frames - self.repeats,
            "keyframes": self.keyframes,
            "model_input": ("plain" if self.prepared_from_s is None
                            else f"prepared from {self.prepared_from_s:.1f}s"),
            "colourfulness": mean_or_none(self.colourfulness),
            "flicker_raw": mean_or_none(self.flicker_raw),
            "flicker_smoothed": mean_or_none(self.flicker_smoothed),
        }


@dataclass
class Still:
    """A keyframe kept for the contact sheet (and, if asked, for upscaling)."""

    t: float
    frame: int
    shot: int
    prepared: bool
    colourfulness: float
    before: np.ndarray
    after: np.ndarray
    full: np.ndarray | None = None


# --------------------------------------------------------------------------- pipeline


class ArchiveRestorePipeline:
    def __init__(self, config: ArchiveRestoreConfig, colouriser=None, upscaler=None) -> None:
        self.config = config
        if colouriser is None:
            from models import Colouriser

            colouriser = Colouriser(config.model.weights)
        self.colouriser = colouriser
        self._upscaler = upscaler
        self.decisions = load_review(config.decisions) if config.decisions else None
        if self.decisions:
            check_decisions(self.decisions)

    # -- runner hooks --------------------------------------------------------------------

    def start(self, info: VideoInfo) -> None:
        shots, colour = self.config.shots, self.config.colour
        self.info = info
        self.detector = ShotDetector(**shots.model_dump())
        self.scheduler = KeyframeScheduler(fps=colour.keyframe_fps)
        self.smoother = ChromaSmoother(strength=colour.smoothing, motion_gate=colour.motion_gate)
        self.tamer = ChromaTamer(**self.config.tame.model_dump())
        self.policy = GreyShotPolicy(threshold=colour.grey_threshold, window=colour.grey_window,
                                     enabled=colour.rescue_grey)
        self.shots: list[Shot] = []
        self.rows: list[dict] = []
        self.stills: list[Still] = []
        self._still_every = 0.5
        self._next_still = 0.0
        self._ab_raw: np.ndarray | None = None
        self._previous_key: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.model_calls = {"plain": 0, "prepared": 0}
        self.model_seconds = 0.0
        self.colourfulness_raw: list[float] = []
        self.colourfulness_smoothed: list[float] = []
        self.colourfulness_tamed: list[float] = []
        page = self.config.page
        self.clip = LayerClip(info, 2, page.width, page.crf) if page else None
        self._writer: VideoWriter | None = None
        self._colour_dir: Path | None = None
        if self.config.output.colour_video:
            self._colour_dir = Path(tempfile.mkdtemp(prefix="archive-restore-"))
            self._writer = VideoWriter(self._colour_dir / "colour.mp4", fps=info.fps)
            self._writer.__enter__()

    def process(self, frame: np.ndarray, index: int) -> np.ndarray:
        if self.decisions and not self.shots:
            self.decisions.check(self.info, frame)
        t = index / self.info.fps
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        change = self.detector.update(grey)
        if change.cut or not self.shots:
            self._new_shot(index, t)
        shot = self.shots[-1]
        shot.frames += 1
        shot.repeats += int(change.repeat)
        shot.end_frame, shot.end_s = index, t

        full_l = lightness(frame)
        row = {"time_s": round(t, 3), "frame": index, "shot": shot.index,
               "cut": int(change.cut), "repeat": int(change.repeat), "keyframe": 0}
        key = self.scheduler.is_keyframe(t, change)
        if key:
            row.update(self._colour_keyframe(frame, t, shot))
        height, width = full_l.shape
        ab = cv2.resize(self.smoother.state, (width, height), interpolation=cv2.INTER_LINEAR)
        colour = compose(full_l, ab, shot.tone(self.tamer))
        row["model_input"] = "prepared" if self.policy.prepared else "plain"
        row["sharpness"] = round(sharpness(grey), 1)
        row["noise"] = round(noise_sigma(grey), 3)
        # "grey" judges the model's colour before the tame step, like the rescue does: the
        # step tones colour down on purpose, which must not count as the model failing.
        shown = colourfulness(colour)
        toned = self.tamer.enabled or shot.strength != 1
        untamed = colourfulness(compose(full_l, ab)) if toned else shown
        row["colourfulness_untamed"] = round(untamed, 2)
        row["colourfulness"] = round(shown, 2)
        row["grey"] = int(row["colourfulness_untamed"] < self.config.colour.grey_threshold)
        shot.colourfulness.append(row["colourfulness"])
        self.rows.append(row)
        if self._writer is not None:
            self._writer.write(colour)
        if self.clip is not None:
            self.clip.add(index, frame, colour)
        if key and t >= self._next_still:
            self._keep_still(frame, colour, t, index, shot, row["colourfulness"])
        return self._annotate(frame, colour, t, shot, row)

    def table(self) -> list[dict]:
        rows = [shot.row() for shot in self.shots]
        if self.decisions:
            rows = [{**row, "decision": shot.decision}
                    for row, shot in zip(rows, self.shots, strict=True)]
        return rows

    def summary(self) -> dict:
        rows = self.rows
        keys = [r for r in rows if r["keyframe"]]
        raw = mean_or_none(r.get("flicker_raw") for r in keys)
        smooth = mean_or_none(r.get("flicker_smoothed") for r in keys)
        c_raw = mean_or_none(self.colourfulness_raw)
        c_smooth = mean_or_none(self.colourfulness_smoothed)
        c_tamed = mean_or_none(self.colourfulness_tamed)
        return {
            "settings": {
                "colour_model": f"qaihub:{self.config.model.weights}",
                **self.config.colour.model_dump(),
                "tame": self.config.tame.model_dump(),
                "shots": self.config.shots.model_dump(),
            },
            "frames": len(rows),
            "repeated_frames": sum(r["repeat"] for r in rows),
            "distinct_frames": len(rows) - sum(r["repeat"] for r in rows),
            "shots": len(self.shots),
            "cuts_s": [s.start_s for s in self.shots[1:]],
            "keyframes": len(keys),
            "keyframes_per_second": (round(len(keys) / (len(rows) / self.info.fps), 2)
                                     if rows else None),
            "model_calls": dict(self.model_calls),
            "model_seconds": round(self.model_seconds, 1),
            "prepared_shots": [s.index for s in self.shots if s.prepared_from_s is not None],
            "grey_frames": sum(r["grey"] for r in rows),
            "colourfulness_mean": mean_or_none(r["colourfulness"] for r in rows),
            "colourfulness_untamed_mean": mean_or_none(r["colourfulness_untamed"] for r in rows),
            "keyframe_colourfulness_raw": c_raw,
            "keyframe_colourfulness_smoothed": c_smooth,
            "keyframe_colourfulness_tamed": c_tamed,
            "flicker_raw_mean": raw,
            "flicker_smoothed_mean": smooth,
            "flicker_reduction_pct": (round(100 * (1 - smooth / raw), 1)
                                      if raw and smooth is not None else None),
            "sharpness_mean": mean_or_none(r["sharpness"] for r in rows),
            "noise_mean": mean_or_none(r["noise"] for r in rows),
            "per_shot": self.table(),
            **({"decisions": self.config.decisions.name, "softer": self.config.softer}
               if self.decisions else {}),
            "note": "The colours are invented by the model, not recovered from the film.",
        }

    def finish(self, output_dir: Path, stem: str) -> dict[str, Path]:
        output_dir = Path(output_dir)
        extras: dict[str, Path] = {}
        if self._writer is not None and self._colour_dir is not None:
            self._writer.__exit__(None, None, None)
            self._writer = None
            target = output_dir / f"{stem}_colour.mp4"
            shutil.move(str(self._colour_dir / "colour.mp4"), target)
            shutil.rmtree(self._colour_dir, ignore_errors=True)
            extras["colour"] = target
        frames_csv = write_table(output_dir / f"{stem}_frames.csv", self.rows)
        extras["frames"] = frames_csv
        frames_json = output_dir / f"{stem}_frames.json"
        with open(frames_json, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(self.rows, handle, indent=1)
        extras["json"] = frames_json
        if self.stills:
            sheet = output_dir / f"{stem}_sheet.png"
            cv2.imwrite(str(sheet), self.contact_sheet())
            extras["sheet"] = sheet
        if self.config.upscale.enabled and self.stills:
            extras.update(self._upscale_stills(output_dir, stem))
        if self.clip is not None and self.rows:
            extras.update(write_page(
                output_dir / f"{stem}_review.html", self.config.page, self.clip, self.shots,
                self.rows, self.info.fps, self.config.source, self.decisions))
        return extras

    # -- steps ---------------------------------------------------------------------------

    def _new_shot(self, index: int, t: float) -> None:
        given = given_for(self.decisions, index)
        self.shots.append(Shot(
            index=len(self.shots) + 1, start_frame=index, start_s=round(t, 3),
            decision=(given.answer or KEEP) if given else "",
            strength=strength_of(given, self.config.softer)))
        self.smoother.reset()
        self.scheduler.reset()
        self.policy.on_cut()
        self._previous_key = None

    def _predict(self, frame: np.ndarray, prepared: bool) -> np.ndarray:
        colour = self.config.colour
        source = (prepare_grey_shot(frame, colour.denoise_h, colour.stretch_low,
                                    colour.stretch_high) if prepared else frame)
        started = time.perf_counter()
        ab = self.colouriser.predict(source)
        self.model_seconds += time.perf_counter() - started
        self.model_calls["prepared" if prepared else "plain"] += 1
        return ab

    def _colour_keyframe(self, frame: np.ndarray, t: float, shot: Shot) -> dict:
        small = cv2.resize(frame, (MODEL_SIZE, MODEL_SIZE), interpolation=cv2.INTER_AREA)
        small_l = lightness(small)
        row: dict = {"keyframe": 1}
        prepared = self.policy.prepared
        ab = self._predict(frame, prepared)
        # The grey test looks at the model's colour as it is, before smoothing and before the
        # tame step: the cap lowers colourfulness on purpose and must not make a shot look grey.
        c_raw = colourfulness(compose(small_l, ab))
        if not prepared:
            row["colourfulness_plain"] = round(c_raw, 2)
            if self.policy.check(c_raw):
                shot.prepared_from_s = round(t, 3)
                ab = self._predict(frame, prepared=True)
                c_raw = colourfulness(compose(small_l, ab))
        row["colourfulness_raw"] = round(c_raw, 2)
        smoothed = self.smoother.update(ab, small_l).copy()
        self.colourfulness_raw.append(c_raw)
        self.colourfulness_smoothed.append(colourfulness(compose(small_l, smoothed)))
        self.colourfulness_tamed.append(colourfulness(compose(small_l, smoothed, self.tamer)))
        # Flicker is measured on the colour as shown (after the tame step when it is on),
        # without and with smoothing.
        tone = shot.tone(self.tamer)
        ab, smoothed = tone(ab, small_l), tone(smoothed, small_l)
        if self._previous_key is not None:
            prev_ab, prev_smoothed, prev_l = self._previous_key
            flicker = chroma_flicker(ab, prev_ab, small_l, prev_l)
            flicker_s = chroma_flicker(smoothed, prev_smoothed, small_l, prev_l)
            if flicker is not None and flicker_s is not None:
                row["flicker_raw"] = round(flicker, 3)
                row["flicker_smoothed"] = round(flicker_s, 3)
                shot.flicker_raw.append(flicker)
                shot.flicker_smoothed.append(flicker_s)
        self._previous_key = (ab, smoothed, small_l)
        shot.keyframes += 1
        return row

    def _keep_still(self, frame, colour, t, index, shot, colourful) -> None:
        def small(image):
            return cv2.resize(image, (320, round(320 * image.shape[0] / image.shape[1])),
                              interpolation=cv2.INTER_AREA)

        self.stills.append(Still(
            t=t, frame=index, shot=shot.index, prepared=self.policy.prepared,
            colourfulness=colourful, before=small(frame), after=small(colour),
            full=colour.copy() if self.config.upscale.enabled else None))
        limit = 4 * self.config.output.sheet_frames
        if len(self.stills) > limit:
            self.stills = thin_out(self.stills, limit)
            self._still_every *= 2
        self._next_still = t + self._still_every

    def _annotate(self, frame, colour, t, shot: Shot, row: dict) -> np.ndarray:
        output = self.config.output
        x = wipe_position(t, frame.shape[1], output.wipe_period, output.wipe_position)
        out = wipe(frame, colour, x)
        scale = text_scale(out)
        _label(out, "ORIGINAL", (8, round(22 * scale / 0.4)), scale)
        text = "COLOUR (INVENTED)"
        (width, _), _ = cv2.getTextSize(text, FONT, scale, 1)
        _label(out, text, (out.shape[1] - width - 10, round(22 * scale / 0.4)), scale)
        if output.show_panel:
            draw_panel(out, [["shot", shot.index],
                             ["input", "denoised" if self.policy.prepared else "plain"],
                             ["colourful", f"{row['colourfulness']:.0f}"]],
                       anchor="bottom-left", opacity=0.6)
        return out

    # -- extra pictures ------------------------------------------------------------------

    def contact_sheet(self, columns: int = 2) -> np.ndarray:
        picks = evenly(self.stills, self.config.output.sheet_frames)
        tiles = []
        for still in picks:
            pair = np.hstack([still.before, still.after])
            caption = np.full((24, pair.shape[1], 3), 32, np.uint8)
            mode = "denoised input" if still.prepared else "plain input"
            cv2.putText(caption, f"{still.t:5.1f} s   shot {still.shot}   {mode}   "
                                 f"colourfulness {still.colourfulness:.0f}",
                        (6, 17), FONT, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(np.vstack([caption, pair]))
        blank = np.zeros_like(tiles[0])
        while len(tiles) % columns:
            tiles.append(blank)
        rows = [np.hstack(_spaced(tiles[i:i + columns], axis=1))
                for i in range(0, len(tiles), columns)]
        header = np.full((34, rows[0].shape[1], 3), 16, np.uint8)
        cv2.putText(header, "Left of each pair: the film. Right: colour invented by DDColor "
                            "- not the real colours.", (8, 23), FONT, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)
        return np.vstack([header, *_spaced(rows, axis=0)])

    def _upscale_stills(self, output_dir: Path, stem: str) -> dict[str, Path]:
        upscale = self.config.upscale
        if self._upscaler is None:
            from models import Upscaler

            self._upscaler = Upscaler(upscale.weights)
        upscaler = self._upscaler
        extras: dict[str, Path] = {}
        results = []
        for k, still in enumerate(evenly(self.stills, upscale.stills), start=1):
            image = still.full
            started = time.perf_counter()
            esrgan = upscaler.upscale(image)
            seconds = time.perf_counter() - started
            baseline = bicubic_unsharp(image, upscaler.scale)
            # Honest check: halve the frame, upscale it, bring it back to the frame's size and
            # compare with the frame itself. Detail that is real moves towards the frame.
            height, width = image.shape[:2]
            half = cv2.resize(image, (width // 2, height // 2), interpolation=cv2.INTER_AREA)
            back = {name: cv2.resize(up, (width, height), interpolation=cv2.INTER_AREA)
                    for name, up in (("bicubic_unsharp", bicubic_unsharp(half, upscaler.scale)),
                                     ("esrgan", upscaler.upscale(half)))}
            base = f"{stem}_still{k}"
            paths = {"esrgan": output_dir / f"{base}_esrgan_x4.jpg",
                     "bicubic_unsharp": output_dir / f"{base}_bicubic_x4.jpg",
                     "compare": output_dir / f"{base}_compare.png"}
            cv2.imwrite(str(paths["esrgan"]), esrgan, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(paths["bicubic_unsharp"]), baseline, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(paths["compare"]),
                        _compare_crops(image, baseline, esrgan, upscaler.scale, upscale.crop))
            extras.update({f"still{k}_{name}": path for name, path in paths.items()})
            results.append({
                "still": k, "time_s": round(still.t, 2), "frame": still.frame,
                "esrgan_seconds": round(seconds, 1),
                "psnr_from_half_bicubic_unsharp": round(psnr(back["bicubic_unsharp"], image), 2),
                "psnr_from_half_esrgan": round(psnr(back["esrgan"], image), 2),
                "sharpness_bicubic_unsharp": round(sharpness(
                    cv2.cvtColor(baseline, cv2.COLOR_BGR2GRAY)), 1),
                "sharpness_esrgan": round(sharpness(cv2.cvtColor(esrgan, cv2.COLOR_BGR2GRAY)), 1),
            })
        path = write_table(output_dir / f"{stem}_upscale.csv", results)
        extras["upscale"] = path
        self.upscale_results = results
        return extras


def _label(image: np.ndarray, text: str, origin: tuple[int, int], scale: float) -> None:
    for colour, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(image, text, origin, FONT, scale, colour, thickness, cv2.LINE_AA)


def _spaced(images: list[np.ndarray], axis: int, gap: int = 6) -> list[np.ndarray]:
    out = []
    for i, image in enumerate(images):
        if i:
            shape = list(image.shape)
            shape[axis] = gap
            out.append(np.zeros(shape, np.uint8))
        out.append(image)
    return out


def _compare_crops(image, baseline, esrgan, scale: int, crop: float) -> np.ndarray:
    """The centre of the still, ``scale`` times larger: pixels as they are, bicubic + unsharp,
    Real-ESRGAN."""
    height, width = image.shape[:2]
    cw, ch = max(8, round(width * crop)), max(8, round(height * crop))
    x0, y0 = (width - cw) // 2, (height - ch) // 2
    panels = [
        ("film frame, pixels enlarged", cv2.resize(image[y0:y0 + ch, x0:x0 + cw], None,
                                                   fx=scale, fy=scale,
                                                   interpolation=cv2.INTER_NEAREST)),
        ("bicubic + unsharp", baseline[y0 * scale:(y0 + ch) * scale, x0 * scale:(x0 + cw) * scale]),
        ("Real-ESRGAN x4v3 (detail is generated)",
         esrgan[y0 * scale:(y0 + ch) * scale, x0 * scale:(x0 + cw) * scale]),
    ]
    tiles = []
    for name, panel in panels:
        caption = np.full((26, panel.shape[1], 3), 32, np.uint8)
        cv2.putText(caption, name, (6, 18), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(np.vstack([caption, panel]))
    return np.hstack(_spaced(tiles, axis=1))
