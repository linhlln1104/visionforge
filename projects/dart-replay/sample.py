"""Pack the 135 source photographs into 45 synchronised triples, without labels."""

import cv2
import numpy as np

from core.paths import REPO_ROOT
from core.video import VideoWriter


def legend(group, step):
    panel = np.full((720, 1280, 3), (46, 32, 18), np.uint8)
    ink = (255, 249, 233)
    mint = (190, 229, 102)

    def text(label, y, size, color=ink):
        cv2.putText(
            panel,
            label,
            (85, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            size,
            color,
            max(2, int(size * 2)),
            cv2.LINE_AA,
        )

    text(f"DART REPLAY      /      GROUP {group:02d}      /      3 VIEWS", 108, 1.3, mint)
    text(["Empty board", "First dart", "Second dart", "Third dart", "Removal"][step], 266, 3.6)
    for k in range(5):
        left = 85 + 222 * k
        cv2.rectangle(
            panel, (left, 335), (left + 204, 350), mint if k <= step else (94, 74, 52), -1
        )
    text("Compare the tip across three cameras.", 464, 1.45)
    text("Original images by Ercan Akyurek", 595, 1.1)
    text("Dartscribe  /  CC BY-SA 4.0  /  replay of stills", 653, 1.05, mint)
    return panel


def pack():
    bank = REPO_ROOT / "outputs/pilot-53/dart-replay"
    names = (REPO_ROOT / "feasibility/dart-replay/groups.txt").read_text().splitlines()
    path = REPO_ROOT / "outputs/dart-replay/repacked.mp4"
    paths = [
        bank / name / f"{prefix}-device-{camera}.jpg"
        for name in names
        for prefix in ("throw-0", "throw-1", "throw-2", "throw-3", "takeout-2")
        for camera in range(3)
    ]
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError("Run python feasibility/dart-replay/prepare.py first.")
    with VideoWriter(path, 1, crf=21) as writer:
        for i in range(0, len(paths), 3):
            g, step = divmod(i // 3, 5)
            a, b, c = [cv2.imread(str(src)) for src in paths[i : i + 3]]
            writer.write(np.vstack((np.hstack((a, b)), np.hstack((c, legend(g, step))))))
    print(path, path.stat().st_size)


if __name__ == "__main__":
    pack()
