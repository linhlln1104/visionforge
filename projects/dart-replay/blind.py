"""Prepare human-only call sheets. Compare exact beds only after the sheet is complete."""

import csv
import hashlib
from pathlib import Path

from logic import MARKS

from core.runner import write_table
from core.video import video_info


def template(source):
    info = video_info(source)
    n = info.total_frames
    if not n or n % 5 or info.width % 2 or info.height % 2 or info.width * 9 != info.height * 16:
        raise ValueError("Use a 16:9 replay with complete five-frame groups and known length.")
    with Path(source).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return [
        dict(source_sha256=digest, group=i // 5, step=i % 5, call="Pending")
        for i in range(n)
        if i % 5 in (1, 2, 3)
    ]


def read_calls(source, path=None):
    rows = template(source)
    if path is None:
        return rows
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(rows[0]):
            raise ValueError("Upload a blind_calls.csv sheet without assisted or model columns.")
        for row in rows:
            actual = next(reader, None)
            if (
                not actual
                or None in actual
                or any(actual[key] != str(row[key]) for key in ("source_sha256", "group", "step"))
            ):
                raise ValueError("Expected every throw in order for this exact recording.")
            if actual["call"] not in MARKS:
                raise ValueError("Invalid bed. Use Unclear for unreadable throws.")
            row["call"] = actual["call"]
        if next(reader, None) is not None:
            raise ValueError("Extra throws in the call sheet.")
    return rows


def require_complete(calls):
    if not calls or any(row["call"] not in MARKS[1:] for row in calls):
        raise ValueError("Finish all pending calls first. Use Unclear if necessary.")


def compare(calls, predictions):
    require_complete(calls)
    if len(predictions) % 5 or len(predictions) // 5 * 3 != len(calls):
        raise ValueError("Comparison requires a full run of the same replay.")
    detail = []
    for i, row in enumerate(calls):
        group, step = i // 3, i % 3 + 1
        frame = group * 5 + step
        pred = predictions[frame]
        if (row["group"], row["step"]) != (group, step) or (
            pred["frame"],
            pred["group"],
            pred["step"],
        ) != (frame, group, step):
            raise ValueError("Throw order mismatch.")
        entry = dict(row, reason=pred["reason"])
        for key in ("single", "suggestion"):
            bed = pred[key]
            if bed and bed not in MARKS[2:]:
                raise ValueError("Unexpected model bed.")
            entry[key] = bed
            entry[key + "_result"] = (
                "unclear"
                if row["call"] == "Unclear"
                else "held"
                if not bed
                else "same"
                if row["call"] == bed
                else "different"
            )
        detail.append(entry)
    return detail


def report(calls, result):
    rows = compare(calls, result.table)
    path = write_table(
        result.table_path.with_name(result.table_path.stem + "_comparison.csv"), rows
    )
    summaries = []
    for key, label in (("single", "Camera 0"), ("suggestion", "Three cameras")):
        counts = [
            sum(r[key + "_result"] == kind for r in rows)
            for kind in ("same", "different", "held", "unclear")
        ]
        summaries.append(
            f"{label} — {counts[0]} same bed, {counts[1]} different, "
            f"{counts[2]} held on readable throws, {counts[3]} unclear."
        )
    return rows, path, summaries
