"""Shared helpers for exporting calibrated capture data."""

import fcntl
import json
import os
import re
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def load_calibration(root):
    path = root / "calibration.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run scripts/dataset/calibration.py {root} "
            "to save source intrinsics, distortion and Blender poses first."
        )
    calibration = json.loads(path.read_text(encoding="utf-8"))
    if calibration.get("version") != 1:
        raise ValueError("Unsupported calibration.json version")
    cameras = calibration["cameras"]
    central = calibration["central_camera"]
    if len(cameras) != 9 or central not in cameras:
        raise ValueError("Calibration must contain nine cameras and a central camera")
    width, height = calibration["width"], calibration["height"]
    if not isinstance(width, int) or not isinstance(height, int) or min(width, height) < 1:
        raise ValueError("Invalid calibrated image dimensions")
    target = np.array(calibration["output_intrinsics"], dtype=float)
    angle = calibration["camera_angle_x"]
    if target.shape != (3, 3) or not np.isfinite(target).all():
        raise ValueError("Invalid output intrinsics")
    if not np.isfinite(angle) or not 0 < angle < np.pi:
        raise ValueError("Invalid camera_angle_x")
    focal = width / (2 * np.tan(angle / 2))
    expected = [[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]]
    if not np.allclose(target, expected):
        raise ValueError("Output intrinsics disagree with NeRF camera_angle_x")
    for name, camera in cameras.items():
        if not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError(f"Invalid camera folder name: {name}")
        intrinsics = np.array(camera["source_intrinsics"], dtype=float)
        distortion = np.array(camera["distortion"], dtype=float)
        pose = np.array(camera["transform_matrix"], dtype=float)
        if (camera["model"] != "SIMPLE_RADIAL" or intrinsics.shape != (3, 3)
                or distortion.shape != (4,) or not np.isfinite(intrinsics).all()
                or not np.isfinite(distortion).all()
                or min(intrinsics[0, 0], intrinsics[1, 1]) <= 0):
            raise ValueError(f"Invalid source calibration for {name}")
        if (pose.shape != (4, 4) or not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0, 0, 0, 1])
                or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3))
                or not np.isclose(np.linalg.det(pose[:3, :3]), 1)):
            raise ValueError(f"Invalid Blender pose for {name}")
        if camera["split"] != ("test" if name == central else "train"):
            raise ValueError(f"Invalid camera split for {name}")
    return calibration


def list_camera_images(root, name):
    folder = root / "scene" / name
    return sorted(
        (path for path in folder.iterdir()
         if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda path: path.name,
    ) if folder.is_dir() else []


def filename_frame_id(path):
    suffix = re.search(r"([0-9]+)$", path.stem)
    return int(suffix.group(1)) if suffix else None


def output_geometry(calibration, downsample):
    if not isinstance(downsample, int) or downsample < 1:
        raise ValueError("Downsample must be a positive integer divisor")
    width, height = calibration["width"], calibration["height"]
    output_width, output_height = width // downsample, height // downsample
    if min(output_width, output_height) < 1:
        raise ValueError("Downsample produces an empty image")

    focal = float(calibration["output_intrinsics"][0][0]) * output_width / width
    target = np.array([
        [focal, 0, output_width / 2],
        [0, focal, output_height / 2],
        [0, 0, 1.],
    ])
    # Rectify at sensor resolution, then area-average to avoid aliasing.
    # Account for integer rounding in each dimension while retaining square pixels
    # and a centered principal point, as required by the RefracGS NeRF loader.
    rectification_target = np.diag([width / output_width, height / output_height, 1.]) @ target
    metadata = {
        "camera_angle_x": float(2 * np.arctan(output_width / (2 * focal))),
        "w": output_width,
        "h": output_height,
        "fl_x": focal,
        "fl_y": focal,
        "cx": output_width / 2,
        "cy": output_height / 2,
        "camera_model": "PINHOLE",
    }
    return metadata, rectification_target


def export_camera_images(calibration, camera, images, geometry, denoise, rgba=False):
    metadata, rectification_target = geometry
    width, height = calibration["width"], calibration["height"]
    output_size = (metadata["w"], metadata["h"])
    map_x, map_y = cv2.initUndistortRectifyMap(
        np.array(camera["source_intrinsics"], dtype=float),
        np.array(camera["distortion"], dtype=float),
        None, rectification_target, (width, height), cv2.CV_32FC1,
    )
    for source, destination in images:
        pixels = cv2.imread(str(source), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if pixels is None or pixels.shape[:2] != (height, width):
            raise ValueError(f"Scene image is unreadable or does not match calibration size: {source}")
        if denoise:
            # Apply light luminance/color NLM at sensor resolution before resampling.
            pixels = cv2.fastNlMeansDenoisingColored(
                pixels, None, h=3., hColor=3., templateWindowSize=7, searchWindowSize=21
            )
        rectified = cv2.remap(pixels, map_x, map_y, cv2.INTER_LINEAR)
        if output_size != (width, height):
            rectified = cv2.resize(rectified, output_size, interpolation=cv2.INTER_AREA)
        if rgba:
            rectified = cv2.cvtColor(rectified, cv2.COLOR_BGR2BGRA)
        if not cv2.imwrite(str(destination), rectified, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(f"Could not write {destination}")


def write_transforms(output, metadata, train, test):
    for split, frames in (("train", train), ("test", test), ("val", test)):
        (output / f"transforms_{split}.json").write_text(
            json.dumps({**metadata, "frames": frames}, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )


def check_output_directory(destination):
    if destination.is_symlink() or (destination.exists() and not destination.is_dir()):
        raise ValueError(f"Output must be a directory: {destination}")


@contextmanager
def staged_output(destination):
    check_output_directory(destination)
    root = destination.parent
    with TemporaryDirectory(prefix=".export-", dir=root) as temporary:
        work = Path(temporary)
        staged = work / "dataset"
        staged.mkdir()
        yield staged
        root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(root_fd, fcntl.LOCK_EX)
            check_output_directory(destination)
            with ExitStack() as rollback:
                if destination.exists():
                    previous = destination.rename(work / "previous")
                    rollback.callback(previous.rename, destination)
                staged.rename(destination)
                rollback.pop_all()
        finally:
            os.close(root_fd)
