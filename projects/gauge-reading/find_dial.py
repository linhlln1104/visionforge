"""Find the dial circles in a video once, and read off calibration angles.

    python projects/gauge-reading/find_dial.py                     # the config's gauges
    python projects/gauge-reading/find_dial.py --source my.mp4 --find
    python projects/gauge-reading/find_dial.py --source my.mp4 --circle 640 360 150

Draws on a still - the median of a few frames spread over the video, so a moving needle
smears out - and writes a JPEG:

- without ``--find`` / ``--circle``: each gauge of the config with its dial circle, its
  calibration marks (yellow) and a protractor of clock angles;
- ``--find``: circle candidates by the Hough transform, numbered, each with a protractor, and
  a ``dial:`` block per candidate to paste into ``config.yaml``;
- ``--circle CX CY R``: a protractor on a circle you give in pixels.

The protractor shows clock angles (degrees clockwise from 12 o'clock) every 10 degrees,
labelled every 30: read the angle of two (or more) numbered marks off it for
``calibration``. A Hough circle is often the bezel or the outer ring, not the tick circle:
shrink the radius until the circle runs through the tick ends (``--circle``), and check the
centre - the ticks must point at it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from logic import Dial, clock_to_image, find_dials
from pipeline import GaugeReadingConfig

from core.config import load_config
from core.video import read_frames, video_info

HERE = Path(__file__).resolve().parent
COLOURS = [(255, 200, 0), (0, 160, 255), (0, 220, 120), (255, 0, 255), (0, 255, 255),
           (255, 255, 255)]


def median_still(source: Path, count: int = 15) -> np.ndarray:
    """Median of ``count`` frames spread over the video (all frames of a short one)."""
    info = video_info(source)
    total = info.total_frames or count
    wanted = set(np.linspace(0, max(0, total - 1), min(count, total)).round().astype(int))
    frames = [f for i, f in enumerate(read_frames(source)) if i in wanted]
    if not frames:
        raise SystemExit(f"no frame could be read from {source}")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def draw_protractor(image: np.ndarray, dial: Dial, colour, label: str | None = None) -> None:
    """The circle, its centre and clock angles every 10 degrees (labelled every 30)."""
    centre = (round(dial.cx), round(dial.cy))
    cv2.circle(image, centre, round(dial.radius), colour, 1, cv2.LINE_AA)
    cv2.drawMarker(image, centre, colour, cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
    scale = max(0.35, dial.radius / 400)
    for clock in range(0, 360, 10):
        a = clock_to_image(clock)
        inner = 1.0 if clock % 30 else 0.96
        p0, p1 = dial.point_at(a, inner), dial.point_at(a, 1.06)
        cv2.line(image, (round(p0[0]), round(p0[1])), (round(p1[0]), round(p1[1])), colour, 1,
                 cv2.LINE_AA)
        if clock % 30 == 0:
            x, y = dial.point_at(a, 1.15)
            text = str(clock)
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            org = (round(x - w / 2), round(y + h / 2))
            cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3,
                        cv2.LINE_AA)
            cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1,
                        cv2.LINE_AA)
    if label:
        org = (round(dial.cx + 6), round(dial.cy - 6))
        cv2.putText(image, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 1, cv2.LINE_AA)


def dial_yaml(dial: Dial, width: int, height: int) -> str:
    """A ``dial:`` block in relative units: the centre and the point straight above it."""
    cx, cy = dial.cx / (width - 1), dial.cy / (height - 1)
    ty = max(0.0, (dial.cy - dial.radius) / (height - 1))
    return (f"dial:\n  start: [{cx:.5f}, {cy:.5f}]\n  end: [{cx:.5f}, {ty:.5f}]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--source", type=Path, help="video (default: the config's source)")
    parser.add_argument("--find", action="store_true", help="find circle candidates (Hough)")
    parser.add_argument("--circle", nargs=3, type=float, metavar=("CX", "CY", "R"),
                        help="draw a protractor on this circle (pixels)")
    parser.add_argument("--sensitivity", type=float, default=30.0,
                        help="Hough accumulator threshold; lower finds more (default 30)")
    parser.add_argument("--min-radius", type=int, help="smallest circle, pixels")
    parser.add_argument("--max-radius", type=int, help="largest circle, pixels")
    parser.add_argument("--output", type=Path, help="JPEG to write (default: in output_dir)")
    args = parser.parse_args()

    config = load_config(args.config, GaugeReadingConfig)
    source = args.source.resolve() if args.source else config.source
    if not isinstance(source, Path):
        parser.error("this helper needs a video file (save a clip from the camera first)")
    still = median_still(source)
    height, width = still.shape[:2]
    image = still.copy()
    if args.circle:
        dial = Dial(*args.circle)
        draw_protractor(image, dial, COLOURS[0])
        print(dial_yaml(dial, width, height))
    elif args.find:
        found = find_dials(still, args.min_radius, args.max_radius, args.sensitivity)
        if not found:
            print("no circle found: lower --sensitivity or set --min-radius / --max-radius")
        for number, (cx, cy, r) in enumerate(found, start=1):
            dial = Dial(cx, cy, r)
            draw_protractor(image, dial, COLOURS[(number - 1) % len(COLOURS)], f"#{number}")
            print(f"# candidate {number}: centre ({cx:.1f}, {cy:.1f}) px, radius {r:.1f} px")
            print(dial_yaml(dial, width, height) + "\n")
    else:
        for number, gauge in enumerate(config.gauges):
            dial = gauge.dial.to_dial(width, height)
            colour = COLOURS[number % len(COLOURS)]
            draw_protractor(image, dial, colour, gauge.name)
            for mark in gauge.calibration:
                a = clock_to_image(mark.angle)
                p0, p1 = dial.point_at(a, 0.9), dial.point_at(a, 1.0)
                cv2.line(image, (round(p0[0]), round(p0[1])), (round(p1[0]), round(p1[1])),
                         (0, 220, 255), 2, cv2.LINE_AA)
            print(f"{gauge.name}: centre ({dial.cx:.1f}, {dial.cy:.1f}) px, radius "
                  f"{dial.radius:.1f} px, marks "
                  + ", ".join(f"{m.value:g} at {m.angle:g} deg" for m in gauge.calibration))
    output = args.output or config.output_dir / f"{source.stem}_dials.jpg"
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), image)
    print(f"-> {output}")


if __name__ == "__main__":
    main()
