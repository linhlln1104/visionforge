"""Group measured PV losses over complete, uninterrupted five-minute windows."""

import csv
import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

MINUTE = timedelta(minutes=1)
SPAN = 5


@dataclass(frozen=True)
class Reading:
    stamp: datetime
    kw: float | None
    camera_timestamp: datetime | None = None

    @property
    def offset_s(self) -> int | None:
        if self.camera_timestamp is None:
            return None
        return int((self.camera_timestamp - self.stamp).total_seconds())


@dataclass(frozen=True)
class Gap:
    """Inclusive missing minutes, grouped by reason without expanding long outages."""

    start: datetime
    end: datetime
    reason: str

    @property
    def minutes(self):
        return (self.end - self.start) // MINUTE + 1


def gaps(readings: list[Reading]) -> list[Gap]:
    result = []
    for i, r in enumerate(readings):
        if i and r.stamp - readings[i - 1].stamp > MINUTE:
            result.append(
                Gap(readings[i - 1].stamp + MINUTE, r.stamp - MINUTE, "Missing timestamp")
            )
        if r.kw is None:
            if result and result[-1].reason == "Blank kW" and result[-1].end + MINUTE == r.stamp:
                result[-1] = Gap(result[-1].start, r.stamp, "Blank kW")
            else:
                result.append(Gap(r.stamp, r.stamp, "Blank kW"))
    return result


@dataclass(frozen=True)
class Drop:
    first: int
    last: int
    peak: int

    @property
    def after(self) -> int:
        return self.peak + SPAN


def load_meter(path: Path) -> tuple[list[Reading], str | None]:
    """One row per video frame. A blank power cell preserves alignment."""
    readings: list[Reading] = []
    digest = None
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        expected = ["frame", "timestamp", "kw"]
        header = rows.fieldnames or []
        if (
            header[:3] != expected
            or len(set(header)) != len(header)
            or not set(header[3:]) <= {"video_sha256", "camera_timestamp"}
        ):
            raise ValueError(
                "Expected frame,timestamp,kw with optional video_sha256 and camera_timestamp."
            )
        for index, row in enumerate(rows):
            if None in row or None in row.values() or row["frame"].strip() != str(index):
                raise ValueError(f"Expected a complete CSV row for frame {index} (zero-based).")
            stamp = row["timestamp"].strip()
            try:
                if not re.fullmatch(
                    r"[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}(:00)?", stamp
                ):
                    raise ValueError
                moment = datetime.fromisoformat(stamp)
            except ValueError as exc:
                raise ValueError(f"Frame {index} needs YYYY-MM-DD HH:MM in local time.") from exc
            if readings and moment <= readings[-1].stamp:
                raise ValueError(f"Frame {index} has a duplicate or reversed timestamp.")
            value = row["kw"].strip()
            try:
                power = float(value) if value else None
                if power is not None and (not math.isfinite(power) or power < 0):
                    raise ValueError
            except ValueError as exc:
                raise ValueError(f"Frame {index} needs non-negative kW or a blank cell.") from exc
            if "video_sha256" in row:
                key = row["video_sha256"].strip().lower()
                if not re.fullmatch("[a-f0-9]{64}", key) or (digest and key != digest):
                    raise ValueError("Use one consistent video_sha256 on all rows.")
                digest = key
            camera = row.get("camera_timestamp", "").strip()
            try:
                if camera and not re.fullmatch(
                    r"[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}:[0-9]{2}", camera
                ):
                    raise ValueError
                captured = datetime.fromisoformat(camera) if camera else None
            except ValueError as exc:
                raise ValueError(
                    f"Frame {index} needs camera_timestamp YYYY-MM-DD HH:MM:SS or a blank cell."
                ) from exc
            readings.append(Reading(moment, power, captured))
    if not readings:
        raise ValueError("Meter CSV contains no readings.")
    return readings, digest


def measure(series: list[Reading], threshold: float) -> tuple[list[float | None], list[Drop]]:
    """Losses are indexed by window start. Equal peak losses keep the earlier pair."""
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("The drop threshold must be positive and finite.")
    losses = []
    drops = []
    for i in range(len(series) - SPAN):
        window = series[i : i + SPAN + 1]
        # Strictly increasing whole minutes imply all six minutes are present.
        if window[-1].stamp - window[0].stamp != SPAN * MINUTE or any(r.kw is None for r in window):
            losses.append(None)
            continue
        loss = window[0].kw - window[-1].kw
        losses.append(loss)
        if loss < threshold and not math.isclose(loss, threshold, rel_tol=1e-12):
            continue
        if drops and drops[-1].last + 1 == i:
            prev = drops[-1]
            peak = i if loss > losses[prev.peak] else prev.peak
            drops[-1] = Drop(prev.first, i, peak)
        else:
            drops.append(Drop(i, i, i))
    return losses, drops
