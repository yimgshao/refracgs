"""Export one synchronized wet frame using calibration.py results.

Run from the repository root on the Linux server:
    conda activate refracgs
    python scripts/dataset/calibration.py data/case0  # generate calibration.json once
    python scripts/dataset/export_frame.py data/case0 335 --match-mode suffix --downsample 2
    python scripts/dataset/export_frame.py data/case0 1 --match-mode order --downsample 2 --denoise

Reads intrinsics, distortion, Blender poses and splits directly from calibration.json.
With --match-mode suffix (default), frame is the nonnegative number at the end of
the filename stem. For example, 335 matches Pic_2026_11_10_200806_335.bmp.
Leading zeros are ignored. Each camera must contain exactly one matching image.
With --match-mode order, frame is the 1-based index in each camera folder's
supported image files, sorted by full filename in ascending lexicographic order.
The output directory uses the input number in both modes. Rerunning with the
same number replaces that directory, including when the matching mode changes.
Outputs go to <capture>/<frame_number>/images/<camera>.png and transforms_train/test/val.json.
The outer eight cameras form train; the central camera forms identical test/val.
Images use calibrated undistortion and shared centered pinhole intrinsics.
--downsample 2 (default) halves width and height; 1 keeps full resolution.
The positive integer divisor sets output dimensions to width//divisor and height//divisor.
Rectification and area downsampling use intrinsics adjusted to the actual dimensions.
JSONs contain the output dimensions and intrinsics. Poses stay in the calibrated world frame.
--denoise enables light color NLM denoising before undistortion and downsampling.
Denoising is disabled by default; NLM uses h=3, hColor=3, patch=7 and search=21.
A successful rerun replaces the frame output directory.
"""

import argparse
import fcntl
import json
import os
import re
from contextlib import ExitStack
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


def find_frame_images(root, cameras, frame_id, match_mode="suffix"):
    if match_mode not in {"suffix", "order"}:
        raise ValueError("Matching mode must be suffix or order")
    if not isinstance(frame_id, int) or frame_id < 0:
        raise ValueError("Frame number must be a nonnegative integer")
    if match_mode == "order" and frame_id < 1:
        raise ValueError("Order mode uses 1-based indices; frame must be at least 1")

    sources, errors = {}, []
    for name in sorted(cameras):
        folder = root / "scene" / name
        images = sorted(
            (path for path in folder.iterdir()
             if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda path: path.name,
        ) if folder.is_dir() else []
        if match_mode == "order":
            if frame_id > len(images):
                errors.append(f"  {name}: requested image {frame_id}, only {len(images)} images available")
            else:
                sources[name] = images[frame_id - 1]
            continue

        matches = []
        for path in images:
            suffix = re.search(r"([0-9]+)$", path.stem)
            if suffix is not None and int(suffix.group(1)) == frame_id:
                matches.append(path)
        if len(matches) != 1:
            errors.append(f"  {name}: {len(matches)} matches")
        else:
            sources[name] = matches[0]
    if errors:
        raise ValueError(
            f"Cannot select frame {frame_id} with {match_mode} matching.\n" + "\n".join(errors)
        )
    return sources


def export_images(calibration, sources, output, downsample=2, denoise=False):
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
    (output / "images").mkdir()
    train, test = [], []
    for name, source in sources.items():
        camera = calibration["cameras"][name]
        pixels = cv2.imread(str(source), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if pixels is None or pixels.shape[:2] != (height, width):
            raise ValueError(f"Scene image is unreadable or does not match calibration size: {source}")
        if denoise:
            # Apply light luminance/color NLM at sensor resolution before resampling.
            pixels = cv2.fastNlMeansDenoisingColored(
                pixels, None, h=3., hColor=3., templateWindowSize=7, searchWindowSize=21
            )
        map_x, map_y = cv2.initUndistortRectifyMap(
            np.array(camera["source_intrinsics"], dtype=float),
            np.array(camera["distortion"], dtype=float),
            None, rectification_target, (width, height), cv2.CV_32FC1,
        )
        rectified = cv2.remap(pixels, map_x, map_y, cv2.INTER_LINEAR)
        if (output_width, output_height) != (width, height):
            rectified = cv2.resize(
                rectified, (output_width, output_height), interpolation=cv2.INTER_AREA
            )
        relative = Path("images") / f"{name}.png"
        if not cv2.imwrite(str(output / relative), rectified, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(f"Could not write {output / relative}")
        frame = {"file_path": f"./{relative.as_posix()}", "transform_matrix": camera["transform_matrix"]}
        frames = test if camera["split"] == "test" else train
        frames.append(frame)

    for split, frames in (("train", train), ("test", test), ("val", test)):
        metadata = {
            "camera_angle_x": float(2 * np.arctan(output_width / (2 * focal))),
            "w": output_width,
            "h": output_height,
            "fl_x": focal,
            "fl_y": focal,
            "cx": output_width / 2,
            "cy": output_height / 2,
            "camera_model": "PINHOLE",
            "frames": frames,
        }
        (output / f"transforms_{split}.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


def export_frame(root, frame_id, match_mode="suffix", downsample=2, denoise=False):
    calibration = load_calibration(root)
    sources = find_frame_images(root, calibration["cameras"], frame_id, match_mode)
    destination = root / str(frame_id)
    if destination.is_symlink() or (destination.exists() and not destination.is_dir()):
        raise ValueError(f"Frame output must be a directory: {destination}")

    with TemporaryDirectory(prefix=".export_frame-", dir=root) as temporary:
        work = Path(temporary)
        staged = work / "frame"
        staged.mkdir()
        export_images(calibration, sources, staged, downsample, denoise)
        root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(root_fd, fcntl.LOCK_EX)
            with ExitStack() as rollback:
                if destination.exists():
                    previous = destination.rename(work / "previous_frame")
                    rollback.callback(previous.rename, destination)
                staged.rename(destination)
                rollback.pop_all()
        finally:
            os.close(root_fd)
    print(f"Saved 8 train images and 1 shared test/val image to {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("capture", type=Path, help="Capture root with calibration.json and scene/")
    parser.add_argument("frame", type=int, help="Numeric filename suffix or 1-based image index")
    parser.add_argument(
        "--match-mode", choices=("suffix", "order"), default="suffix",
        help="suffix: final filename number (default); order: 1-based index after filename sorting",
    )
    parser.add_argument(
        "--downsample", type=int, default=2,
        help="Positive width/height divisor (default: 2, half resolution; 1: full resolution)",
    )
    parser.add_argument(
        "--denoise", action="store_true",
        help="Enable light color NLM denoising before undistortion and downsampling (default: off)",
    )
    args = parser.parse_args()
    try:
        export_frame(args.capture.resolve(), args.frame, args.match_mode, args.downsample, args.denoise)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
