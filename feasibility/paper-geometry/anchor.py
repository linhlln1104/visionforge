"""Export the fixed projection used in the step 2 review. No ground-truth corners required."""

import json
import sys
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from probe import POINTS, corners, pose


def export(archive_path, dest):
    with ZipFile(archive_path) as archive:
        names = sorted(k for k in archive.namelist() if k.endswith(".jpg"))
        image = cv2.imdecode(np.frombuffer(archive.read(names[300]), np.uint8), 1)
    height, width = image.shape[:2]
    camera = np.array([[width, 0, width / 2], [0, width, height / 2], [0, 0, 1]])
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    quad = corners(detector, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    _, view = pose(quad, camera, None)
    world = (POINTS - (0.5, 0.5, 0)) * 1.8
    xy = cv2.projectPoints(world, *view, camera, None)[0].reshape(-1, 2)
    center = (xy.min(axis=0) + xy.max(axis=0)) / 2
    scale = 396 / np.ptp(xy, axis=0).max()
    crop = np.eye(3)
    crop[:2] = np.column_stack((scale * np.eye(2), 240 - scale * center))
    detail = cv2.warpAffine(image, crop[:2], (480, 480))
    if not cv2.imwrite(str(dest), detail, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(dest)
    rotation = cv2.Rodrigues(view[0])[0]
    shift = view[1].ravel() - rotation @ np.array([0.9, 0.9, 0])
    projection = crop @ camera @ np.column_stack((rotation * 1.8, shift))
    projection = (projection / projection[2, 3]).round(9)
    homogeneous = np.column_stack((POINTS, np.ones(8))) @ projection.T
    assert np.allclose(homogeneous[:, :2] / homogeneous[:, 2:], (xy - center) * scale + 240)
    print(json.dumps(projection.tolist()))


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(__file__).with_name("anchor.jpg"))
